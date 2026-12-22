"""Synchronous, fixed-membership MPS data parallelism over Lulouchi frames."""
import ctypes
import hashlib
import importlib
import math
import os
import random
import shlex
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .core.workload import LossDenominatorError, checked_integer, verify_units
from .precision import autocast, check_precision, precision_mode
from .resource_probe import asitop_power, cpu_ticks, optional, registry
from .mps_cleanup import MPSCleanup
from .monitoring.probe_load import Bandwidth, ProbeLoad, bandwidth_interval
from .ssh import ssh_args, worker_deadline
from .train_memory import counters, sample
from .wire import cpu_thread_info, pack_tensors, receive, receive_sized, send, unpack_tensors


class ResourceGuardError(RuntimeError):
    """A worker stopped before returning its gradient because a hard guard fired."""


class ProbeCeilingExceeded(ResourceGuardError):
    """A reversible trial limit. The next window resets model and optimizer state."""

    def __init__(self, *args, ranks=(), evidence=()):
        super().__init__(*args)
        self.ranks = tuple(ranks)
        self.evidence = tuple(evidence)


class ShardSampler:
    """Positions refer to a global, ordered manifest shared by the replicas."""
    def configure(self, shards, rank, micro, limit):
        self.batch = sum(shards)
        self.start = sum(shards[:rank])
        self.count = shards[rank]
        self.limit = limit
        self.micro = micro
        self.offset = 0
        if limit % self.batch or micro < 1 or min(shards) < 1:
            raise ValueError("The complete steps and microbatches must cover the manifest exactly")

    def __iter__(self):
        for step in range(self.offset, self.offset+self.limit, self.batch):
            for offset in range(self.start, self.start + self.count, self.micro):
                yield list(range(step+offset, step+min(offset+self.micro,self.start+self.count)))


class PositionedSamples(Dataset):
    """Return the manifest position actually fetched by each DataLoader worker."""
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, position):
        return self.data[position], position


def _record_mps_peaks(row, driver, tensor):
    """Observed maxima of overlapping counters. Neither is a physical-memory total."""
    if any(type(n) is not int or n < 0 for n in (driver, tensor)):
        raise ResourceGuardError("Invalid MPS allocation counters")
    row["peak_driver_bytes"] = max(row.get("peak_driver_bytes", 0), driver)
    row["peak_tensor_bytes"] = max(row.get("peak_tensor_bytes", 0), tensor)


class Meter:
    def __init__(self, *, probe=False, dynamic_balance=False):
        self.probe_load = ProbeLoad() if probe else None
        self.bandwidth = Bandwidth() if probe or dynamic_balance else None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.rows = []
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        previous = cpu_ticks()
        while not self.stop.wait(1):
            ticks = cpu_ticks()
            fields = {}
            if ticks and previous:
                diff = [a-b for a,b in zip(ticks,previous)]
                if sum(diff)>0:
                    fields["cpu_pct"] = 100*(1-diff[2]/sum(diff))
            previous = ticks
            if self.probe_load is not None:
                fields.update(self.probe_load.read())
            gpu = optional(lambda: registry("AGXAccelerator")) or {}
            fields["gpu_pct"] = gpu.get("PerformanceStatistics",{}).get("Device Utilization %")
            power = optional(asitop_power) or {}
            fields.update({k:power[k] for k in ("gpu_watts","gpu_freq_mhz","cpu_watts") if k in power})
            # Slow device queries must not straddle the drain with an old VM
            # timestamp. Publish the quick safety readings as one operation.
            with self.lock:
                vm = counters().read()
                fields.update({k:vm[k] for k in ("at","system_used_bytes","physical_free_fraction",
                                                 "physical_bytes","physical_free_bytes","inactive_bytes",
                                                 "speculative_bytes","compressed_bytes","wired_bytes",
                                                 "file_backed_bytes","process_bytes","pressure","vm_pages","boot_id")})
                fields["tensor_bytes"] = torch.mps.current_allocated_memory()
                fields["driver_bytes"] = torch.mps.driver_allocated_memory()
                self.rows.append(fields)

    def drain(self):
        with self.lock:
            rows,self.rows=self.rows,[]
        return rows

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.bandwidth is not None:
            self.bandwidth.close()


def hash_model(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        contiguous = tensor.detach().cpu().contiguous()
        size = contiguous.numel() * contiguous.element_size()
        if size:
            data = (ctypes.c_ubyte * size).from_address(contiguous.data_ptr())
            digest.update(data)
    return digest.hexdigest()


def input_digest(batch):
    """A diagnostic digest for one physical call, excluding loader timing."""
    from torch.utils._pytree import tree_flatten
    leaves, spec = tree_flatten(batch)
    digest = hashlib.sha256(str(spec).encode())
    for value in leaves:
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().data)
        elif value is None or type(value) in (str, int, float, bool, bytes):
            digest.update(repr((type(value).__name__, value)).encode())
        else:
            raise ValueError("audit_numerics supports dense tensors and primitive input leaves")
    return digest.hexdigest()


def sample_digests(batch, count):
    """Hash rows of a dense, batch-first input without retaining any examples."""
    from torch.utils._pytree import tree_flatten, tree_unflatten
    leaves, spec = tree_flatten(batch)
    if not leaves or any(not isinstance(t, torch.Tensor) or t.ndim == 0 or t.shape[0] != count
                         for t in leaves):
        # A custom collate function can return metadata or a non-batch dimension.
        # The existing whole-call digest still describes such inputs.
        return None
    return [input_digest(tree_unflatten([t[i] for t in leaves], spec)) for i in range(count)]


def update_audit(model, bn):
    """Inspect merged gradients and BN state on CPU, without changing the update."""
    gradients = hashlib.sha256()
    squared = []
    for name, parameter in model.named_parameters():
        value = None if parameter.grad is None else parameter.grad.detach().cpu()
        gradients.update(input_digest((name, value)).encode())
        if value is not None:
            squared.append(float(torch.linalg.vector_norm(value, dtype=torch.float64)) ** 2)
    norm = math.sqrt(math.fsum(squared))
    digest = hashlib.sha256()
    for name, layer in bn.items():
        digest.update(name.encode())
        digest.update(input_digest(tuple(layer.buffers())).encode())
    return dict(gradient_l2=norm, gradients_sha256=gradients.hexdigest(),
                bn_buffers_sha256=digest.hexdigest(), bn_layers=len(bn))


def _initial_memory(cfg):
    """Keep the probe target separate from the allocator's hard reserve."""
    target = cfg.get("physical_memory_target")
    limit = cfg.get("mps_limit_bytes")
    if target is None:
        return sample(.80, limit_bytes=limit)
    return sample(physical_target=target, limit_bytes=limit)


def _bn_config(layers):
    return {name: (layer.training, layer.momentum) for name, layer in layers.items()}


def _merge_bn_buffers(layers, initial, replies):
    """Compose fixed-momentum updates in shard order from one shared snapshot."""
    updates = []
    for rank, state in enumerate(replies, 1):
        if not isinstance(state, dict) or state.keys() != initial.keys():
            raise RuntimeError(f"BatchNorm layers differ on rank {rank}")
        for name, (mean0, var0, start) in initial.items():
            layer = layers[name]
            if not isinstance(state[name], (tuple, list)) or len(state[name]) != 3:
                raise RuntimeError(f"Invalid BatchNorm buffers on rank {rank} for {name}")
            mean, var, end = state[name]
            if any(not isinstance(n, torch.Tensor) or n.ndim != 0 or n.dtype != torch.int64
                   or n.device.type != "cpu" for n in (start, end)):
                raise RuntimeError(f"Invalid BatchNorm count on rank {rank} for {name}")
            # A layer can be frozen, skipped or called repeatedly within one forward.
            first, last = start.item(), end.item()
            count = last - first
            if first < 0 or count < 0 or (count and not layer.training):
                raise RuntimeError(f"Unexpected BatchNorm count on rank {rank} for {name}")
            if any(not isinstance(value, torch.Tensor) or value.shape != base.shape or value.dtype != base.dtype
                   for value, base in ((mean, mean0), (var, var0))):
                raise RuntimeError(f"Invalid BatchNorm buffers on rank {rank} for {name}")
            if not count or layer.momentum == 0:
                if not torch.equal(mean, mean0) or not torch.equal(var, var0):
                    raise RuntimeError(f"Unexpected BatchNorm changes on rank {rank} for {name}")
            if count:
                updates.append((name, count, mean, var))
    # Validate every peer before applying any remote update. Only CPU counters
    # were inspected, so there is no per-layer device synchronization.
    for name, count, mean, var in updates:
        layer = layers[name]
        if layer.momentum != 0:
            decay = (1 - layer.momentum) ** count
            for dest, base, value in zip((layer.running_mean, layer.running_var), initial[name][:2], (mean, var)):
                if decay:
                    dest.sub_(base.to(dest)).mul_(decay).add_(value.to(dest))
                else:
                    dest.copy_(value)
        layer.num_batches_tracked.add_(count)


class Replica:
    def __init__(self, cfg):
        self.precision = precision_mode(cfg.get("precision", "fp32"))
        fallback = os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
        if cfg.get("require_native_mps") and fallback != "0":
            raise ValueError("This job requires PYTORCH_ENABLE_MPS_FALLBACK=0 on every Mac")
        self.prepared = "workload" in cfg
        self.receives_batches = "coordinator_samples" in cfg
        if self.prepared:
            from .core.workload import Workload
            self.spec = Workload(cfg["workload"])
        else:
            self.spec = importlib.import_module(cfg["module"])
        torch.set_num_threads(2)
        torch.manual_seed(cfg["seed"])
        net = self.spec.model()
        check_precision(self.precision, net)
        if self.prepared:
            data = (range(cfg["coordinator_samples"]) if self.receives_batches
                    else self.spec.dataset(cfg["data"], cfg["seed"]))
            manifest = cfg["manifest"]
        else:
            data = (self.spec.Images(cfg["data"], cfg["training_images"]) if "training_images" in cfg
                    else self.spec.Images(cfg["data"]))
            manifest = hashlib.sha256(data.manifest.read_bytes()).hexdigest()
        self.identity = dict(host=socket.gethostname(), model=hash_model(net), manifest=manifest,
                             dataset_opened=not self.receives_batches,
                             cpu_threads=cpu_thread_info(),
                             samples=len(data), torch=str(torch.__version__), pid=os.getpid(),
                             precision=self.precision, mps_cpu_fallback=fallback != "0")
        physical_target = cfg.get("physical_memory_target")
        self.physical_memory_target = physical_target
        self.dynamic_balance = bool(cfg.get("dynamic_balance"))
        self.probe_only = cfg.get("probe_only", False)
        if self.probe_only:
            from .core.probe_policy import POLICY
            self.identity["probe_policy"] = POLICY
        self.cleanup = MPSCleanup(cfg.get("mps_cleanup", "balanced"), physical_target)
        self.identity["mps_cleanup"] = self.cleanup.policy
        if receipt := self.cleanup.boundary("startup"):
            self.identity["startup_cleanup"] = receipt
        self.base = _initial_memory(cfg)
        if self.base["pressure"] != 1 or self.base["physical_free_fraction"] <= .20:
            raise RuntimeError("Abnormal pressure or physical free floor reached on " + self.identity["host"])
        if self.probe_only and physical_target and "physical_free_bytes" in self.base:
            from .probe_capacity import margin
            estimate = sum(p.numel() * p.element_size() * (1 + int(p.requires_grad)) for p in net.parameters())
            self.identity["probe_margin"] = margin(self.base["physical_bytes"], self.base["physical_free_bytes"],
                                                    physical_target, estimate)
        self.model = net.to("mps")
        self.params = list(self.model.parameters())
        self.bn = {name:layer for name,layer in self.model.named_modules()
                   if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm) and layer.track_running_stats}
        if any(layer.momentum is None for layer in self.bn.values()):
            raise ValueError("The fixed-group buffer merge requires fixed BN momentum")
        self.sampler = ShardSampler()
        workers = cfg.get("loader_workers", 3)
        self.audit_numerics = cfg.get("audit_numerics", False)
        self.audit_positions = "elastic" in cfg or cfg.get("audit_positions", False)
        if self.audit_positions:
            data = PositionedSamples(data)
        self.loader = DataLoader(data, batch_sampler=self.sampler, num_workers=workers,
                                 persistent_workers=workers > 0, prefetch_factor=1 if workers else None)
        self.meter = Meter(probe=self.probe_only, dynamic_balance=self.dynamic_balance)
        self.identity.update(physical_bytes=self.base["physical_bytes"],baseline_used=self.base["system_used_bytes"],
                             driver_cap_bytes=self.base.get("allocator_budget_bytes"))
        if self.prepared:
            from . import __version__
            from .resource_probe import collect, probe_fingerprint
            self.identity["probe_fingerprint"] = probe_fingerprint(str(torch.__version__), __version__)
            caps=collect("", capability=True)
            self.identity["hardware"]={k:caps.get(k) for k in ("chip","cpu_cores","gpu_cores","memory_available",
                                                                "working_set","thermal_pressure","mps_ready")}
        self.last_pressure=1
        self.probing=cfg.get("probing",False)

    def buffers(self):
        return {name: tuple(t.detach().to("cpu", copy=True)
                            for t in (b.running_mean, b.running_var, b.num_batches_tracked))
                for name, b in self.bn.items()}

    def check_bn_config(self, msg):
        if "bn_config" in msg and msg["bn_config"] != _bn_config(self.bn):
            raise RuntimeError("BatchNorm training mode or momentum differs across replicas")

    def load_packet(self, msg):
        self.check_bn_config(msg)
        with torch.no_grad():
            for param, value in zip(self.params,unpack_tensors(msg.pop("weights"),len(self.params),"mps"),strict=True):
                param.copy_(value)
            for name, value in msg.get("other_buffers", {}).items():
                self.model.get_buffer(name).copy_(value)
            for name,(avg,var,n) in msg.pop("buffers").items():
                layer=self.bn[name]
                layer.running_mean.copy_(avg)
                layer.running_var.copy_(var)
                layer.num_batches_tracked.copy_(n)

    def clear_trial_cache(self, seed=None):
        self.model.zero_grad(set_to_none=True)
        receipt = self.cleanup.boundary("probe_window")
        self.meter.drain()
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        return receipt

    def finish_benchmark(self):
        # The checkpoint has been written and the optimizer has gone out of scope.
        self.model.zero_grad(set_to_none=True)
        self.iterator = self.loader = self.model = None
        self.params.clear()
        self.bn.clear()
        return self.cleanup.boundary("finished")

    def configure(self, shards, rank, micro, limit, offset=0):
        if self.prepared and (len(shards) > 1 or micro < shards[rank]):
            self.spec.check_split(self.model)
        self.sampler.configure(shards, rank, micro, limit)
        self.sampler.offset = offset
        self.next_position = offset + self.sampler.start
        self.iterator = None if self.receives_batches else iter(self.loader)
        self.meter.drain()

    def prime_loader(self,count):
        if self.receives_batches:
            return dict(loader_prime_s=0., workers=0, warm_samples=0)
        # Every worker pool starts on the same held-out tail; reset to zero for training.
        self.sampler.configure([count],0,count,count*3)
        self.sampler.offset=len(self.loader.dataset)-count*3
        t=time.perf_counter()
        self.iterator=iter(self.loader)
        for _ in range(3):
            next(self.iterator)
        return dict(loader_prime_s=time.perf_counter()-t,workers=self.loader.num_workers,
                    prefetch=self.loader.prefetch_factor,warm_samples=count*3)

    def compute(self, total, batches=None):
        thermal = None
        if self.prepared or self.audit_positions:
            from .resource_probe import thermal_pressure
            thermal = thermal_pressure()
            if thermal in ("serious","critical"):
                raise ResourceGuardError("Thermal guard stopped the update on "+self.identity["host"])
        self.model.zero_grad(set_to_none=True)
        loss_sum = fwd = bwd = io_wait = decode = augment = cpu = 0.
        seen = units = expected_units = 0
        checked = self.prepared and self.spec.checked
        if self.receives_batches != (batches is not None):
            raise ValueError("Worker input disagrees with its configured data source")
        calls = math.ceil(self.sampler.count / self.sampler.micro)
        if batches is not None and len(batches) != calls:
            raise ValueError("Coordinator sent an unexpected number of microbatches")
        iterator = self.iterator if batches is None else iter(batches)
        cleanups = []
        actual_sizes = []
        inputs = []
        sample_hashes = []
        if self.probe_only:
            probe_started = time.time()
        bandwidth = self.meter.bandwidth
        peaks = {}
        for index in range(calls):
            vm=counters().read()
            strict_probe = self.probing and (self.probe_only or not self.dynamic_balance)
            self.check_physical([vm], "before microbatch")
            if vm["pressure"]>=4 or (strict_probe and (vm["pressure"]!=1 or vm["physical_free_fraction"]<.25 or
                    vm["vm_pages"]["Swapouts"]>self.base["vm_pages"]["Swapouts"])):
                raise ResourceGuardError("Node memory guard stopped the step on "+self.identity["host"])
            if receipt := self.cleanup.before_microbatch(vm):
                cleanups.append(dict(receipt, physical_call=index+1))
            t=time.perf_counter()
            item = next(iterator)
            if self.audit_positions:
                item, positions = item
                first = self.next_position + seen
                if not torch.equal(positions, torch.arange(first, first+len(positions))):
                    raise RuntimeError("DataLoader returned an unexpected manifest position")
            times = item[-1]
            count = len(times[0])
            actual_sizes.append(count)
            io_wait += time.perf_counter()-t
            if getattr(self, "audit_numerics", False):
                inputs.append(input_digest(item[:-1]))
                if sample_hashes is not None:
                    hashes = sample_digests(item[:-1], count)
                    if hashes is None:
                        sample_hashes = None
                    else:
                        sample_hashes.extend(hashes)
            d,a,c = (float(v.sum()) for v in times)
            decode+=d; augment+=a; cpu+=c
            # One interval spans the first forward through the last synced
            # backward, including any intervening loader waits on this rank.
            if index == 0 and bandwidth is not None:
                start = bandwidth.mark()
            t=time.perf_counter()
            if self.prepared:
                expected = None
                if checked:
                    labels = item[1]
                    if (len(item) != 3 or not isinstance(labels, torch.Tensor) or labels.device.type != "cpu"
                            or labels.shape != (count,) or labels.dtype != torch.int64):
                        raise LossDenominatorError("Missing per-sample integer loss denominators")
                    expected = sum(checked_integer(v) for v in labels.tolist())
                    expected_units += expected
                with autocast(self.precision):
                    loss, batch_units = self.spec.loss_parts(self.model, item[0], count, "mps", expected=expected)
            else:
                with autocast(self.precision):
                    loss = self.spec.forward_loss(self.model, item[0].to("mps"), item[1].to("mps"))
                batch_units = count
            if self.precision == "bf16":
                loss = loss.float()
            units += batch_units
            torch.mps.synchronize()
            fwd += time.perf_counter()-t
            if bandwidth is not None:
                _record_mps_peaks(peaks, torch.mps.driver_allocated_memory(), torch.mps.current_allocated_memory())
            t=time.perf_counter()
            (loss / total).backward()
            torch.mps.synchronize()
            bwd += time.perf_counter()-t
            if bandwidth is not None:
                if index == calls - 1:
                    end = bandwidth.mark()
                _record_mps_peaks(peaks, torch.mps.driver_allocated_memory(), torch.mps.current_allocated_memory())
            loss_sum += loss.item()
            del loss, item, times
            seen+=count
        mem = sample()
        mem["allocator_budget_bytes"] = self.base["allocator_budget_bytes"]
        samples = self.meter.drain()
        pressure=max([mem["pressure"],*(x["pressure"] for x in samples)])
        if not torch.isfinite(torch.tensor(loss_sum)).item():
            raise RuntimeError("Non-finite loss on " + self.identity["host"])
        self.check_physical((mem, *samples), "after backward")
        positions = dict(physical_calls=actual_sizes, micro_calls=len(actual_sizes))
        if inputs:
            positions["input_sha256"] = inputs
            if sample_hashes is not None:
                positions["sample_sha256"] = sample_hashes
        if bandwidth is not None:
            for reading in (mem, *samples):
                _record_mps_peaks(peaks, reading["driver_bytes"], reading["tensor_bytes"])
            positions.update(**peaks, bandwidth=bandwidth_interval(start, end), thermal=thermal)
        if self.probe_only:
            positions.update(probe_started=probe_started, probe_finished=time.time(),
                             actual_micro_sizes=sorted(set(actual_sizes)))
        if self.audit_positions:
            positions.update(sample_start=self.next_position, sample_stop=self.next_position+seen)
            self.next_position += self.sampler.batch
        if checked:
            positions["expected_loss_units"] = expected_units
        return dict(**positions,count=seen,loss_units=units,reader="coordinator" if self.receives_batches else "self",loss_sum=loss_sum,dataset_fetch_worker_s=decode + augment,
                    read_decode_worker_s=None if self.prepared else decode,
                    augment_worker_s=None if self.prepared else augment,loader_cpu_s=cpu,loader_wait_s=io_wait,
                    mps_forward_s=fwd,mps_backward_s=bwd,pressure=pressure,
                    system_peak_bytes=max([mem["system_used_bytes"],*(x["system_used_bytes"] for x in samples)]),
                    memory=mem,samples=samples,mps_cleanup=cleanups)

    def check_physical(self, readings, stage):
        probe = getattr(self, "probe_only", False)
        target = self.physical_memory_target
        peak = 0.
        for row in readings:
            if not .20 < row["physical_free_fraction"] <= 1:
                raise ResourceGuardError(f"Physical free floor on {self.identity['host']} at {stage}")
            if (row.get("boot_id") != self.base.get("boot_id")
                    or row.get("physical_bytes") != self.base.get("physical_bytes")
                    or row["pressure"] not in (1, 2, 4)):
                raise ResourceGuardError(f"Changed or invalid node telemetry on {self.identity['host']} at {stage}")
            occupied = 1 - row["physical_free_fraction"]
            new_swapouts = row["vm_pages"]["Swapouts"] != self.base["vm_pages"]["Swapouts"]
            swapped = new_swapouts or row["vm_pages"].get("Swapins") != self.base["vm_pages"].get("Swapins")
            if occupied >= peak:
                peak, worst = occupied, row
            legacy_limit = (not probe and not self.dynamic_balance and target is not None
                            and occupied > target + .05)
            if swapped or row["pressure"] >= 4 or legacy_limit or (probe and row["pressure"] != 1):
                raise ResourceGuardError(
                    f"Physical memory guard stopped the uncommitted update on {self.identity['host']} "
                    f"{stage}: occupied={occupied:.3f}, pressure={row['pressure']}, new_swapouts={new_swapouts}, "
                    f"swap_changed={swapped}"
                )

        # A reversible rejection must never hide a hard stop in another sample.
        if probe and target is not None and peak > target:
            from .probe_capacity import peak_record
            raise ProbeCeilingExceeded(
                f"{self.identity['host']} exceeded the probe ceiling at {stage}: {peak:.4f} > {target:.4f}",
                evidence=[peak_record(self.base, worst, target, stage)]
            )

    def coordinator_memory(self, stage, rank):
        if self.physical_memory_target is not None or self.dynamic_balance or getattr(self, "probe_only", False):
            measured = sample()
            # The coordinator can spend most of an update waiting for peers.
            # Attribute those samples to this update before publishing it.
            readings = self.meter.drain()
            readings.append(dict(measured, stage=stage))
            rank["samples"].extend(readings)
            for reading in readings:
                rank["system_peak_bytes"] = max(rank["system_peak_bytes"], reading["system_used_bytes"])
                if "peak_driver_bytes" in rank:
                    _record_mps_peaks(rank, reading["driver_bytes"], reading["tensor_bytes"])
            try:
                self.check_physical(readings, stage)
            except ProbeCeilingExceeded as exc:
                exc.ranks = (0,)
                raise

    def close(self):
        self.meter.close()
        self.iterator = self.loader = None


def worker():
    reader = sys.stdin.buffer
    writer = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    try:
        cfg = receive(reader)
        replica = Replica(cfg)
    except Exception as exc:
        send(writer, {"startup_error": f"{type(exc).__name__}: {exc}"})
        raise
    try:
        send(writer,replica.identity)
        while True:
            msg=receive(reader)
            if msg["op"]=="close":break
            if msg["op"] == "audit_bn" and cfg.get("layout_audit"):
                for layer in replica.bn.values():
                    layer.train(msg["training"])
                send(writer, {"ready": True})
                continue
            if msg["op"]=="clear_trial_cache":
                receipt = replica.clear_trial_cache(msg.get("seed"))
                send(writer, {"ready": True, "cleanup": receipt})
                continue
            if msg["op"] == "finish_benchmark":
                send(writer, {"cleanup": replica.finish_benchmark()})
                continue
            if msg["op"]=="prime_loader":
                send(writer,replica.prime_loader(msg["count"]))
                continue
            if msg["op"]=="configure":
                replica.configure(**msg["plan"])
                send(writer,{"ready":True})
                continue
            try:
                replica.load_packet(msg)
                row=replica.compute(msg["total"],msg.pop("batches", None))
                replica.check_bn_config(msg)
                t=time.perf_counter()
                grads=pack_tensors(p.grad for p in replica.params)
            except LossDenominatorError as exc:
                send(writer, {"ready": False, "denominator_error": str(exc)})
                break
            except ProbeCeilingExceeded as exc:
                send(writer, {"ready": False, "probe_ceiling": str(exc), "evidence": exc.evidence})
                continue
            except (ResourceGuardError, torch.OutOfMemoryError) as exc:
                send(writer, {"ready": False, "resource_error": str(exc)})
                raise
            except Exception as exc:
                if isinstance(exc, RuntimeError) and "mps backend out of memory" in str(exc).lower():
                    send(writer, {"ready": False, "resource_error": str(exc)})
                else:
                    send(writer, {"ready": False, "training_error": f"{type(exc).__name__}: {exc}"})
                raise
            row["gradient_pack_s"]=time.perf_counter()-t
            send(writer,{"ready":True})
            send(writer,{"row":row,"grads":grads,"buffers":replica.buffers()})
            del grads
    except EOFError:
        pass
    finally:
        replica.close()


class Link:
    def __init__(self,node,code_dir,log,timeout=None):
        self.name = node["name"]
        self.timeout = timeout
        ssh=ssh_args(node)
        flags=["-B"] if node.get("prepared") else []
        remote=shlex.join(["/usr/bin/caffeinate","-i",node["python"],*flags,"-u","-m","lulouchi.fixed_training"])
        self.proc=subprocess.Popen([*ssh,f"cd {shlex.quote(code_dir)} && exec {remote}"],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)

    def call(self,msg):
        with worker_deadline(self.proc, self.name, self.timeout):
            send(self.proc.stdin,msg)
            reply = receive(self.proc.stdout)
        if "startup_error" in reply:
            raise ValueError(f"{self.name}: {reply['startup_error']}")
        return reply

    def step(self,msg,dispatch_at):
        clock=time.perf_counter
        t=clock()
        with worker_deadline(self.proc, self.name, self.timeout):
            sent=send(self.proc.stdin,msg)
            written=clock()
            status = receive(self.proc.stdout)
            if "denominator_error" in status:
                raise LossDenominatorError(f"{self.name}: {status['denominator_error']}")
            if "probe_ceiling" in status:
                raise ProbeCeilingExceeded(f"{self.name}: {status['probe_ceiling']}", evidence=status.get("evidence", ()))
            if "resource_error" in status:
                raise ResourceGuardError(f"{self.name}: {status['resource_error']}")
            if "training_error" in status:
                raise RuntimeError(f"{self.name}: {status['training_error']}")
            if not status.get("ready"):
                raise RuntimeError("Worker failed before gradient return")
            ready=clock()
            reply,size=receive_sized(self.proc.stdout)
            delivered=clock()
        reply["row"].update(weight_send_s=written-t,gradient_return_s=delivered-ready,
                            gradient_ready_s=ready-dispatch_at,gradient_delivery_s=delivered-dispatch_at,
                            request_bytes=sent,response_bytes=size)
        return reply

    def close(self):
        try:self.proc.stdin.close()
        except BrokenPipeError:pass
        try:self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        self.proc.stdout.close()


class ActiveGroup:
    """The local replica and connected workers participating in this training job."""

    def __init__(self,cfg,nodes,folder):
        precision = precision_mode(cfg.get("precision", "fp32"))
        self.stack=ExitStack()
        self.local_node = cfg.get("local_node", "A")
        self.micro_limits = cfg.get("micro_limits", {})
        # Older staged replicas use this flag for the same per-micro memory checks.
        if cfg.get("strict_memory"):
            cfg = dict(cfg, probing=True)
        self.data_source = cfg.get("data_source", "node")
        if self.data_source not in ("node", "coordinator"):
            raise ValueError("training.data_source must be node or coordinator")
        central = self.data_source == "coordinator" and bool(nodes)
        if self.data_source == "coordinator" and "elastic" in cfg:
            raise ValueError("Coordinator input currently requires fixed membership")
        if central and "workload" not in cfg:
            raise ValueError("Coordinator data delivery requires a prepared workload")
        self.remote_iterators = []
        try:
            worker_cfg = cfg
            if central:
                self.local = Replica(cfg)
                self.stack.callback(self.local.close)
                worker_cfg = dict(cfg, coordinator_samples=self.local.identity["samples"])
            self.pool=self.stack.enter_context(ThreadPoolExecutor(max_workers=max(1,len(nodes) + int("elastic" in cfg))))
            self.links=[]
            starts=[]
            for node in nodes:
                log=self.stack.enter_context((folder/(node["name"]+".log")).open("ab"))
                link=Link(node,cfg["code_dir"],log,timeout=cfg.get("timeout_seconds"))
                self.stack.callback(link.close)
                self.links.append(link)
                starts.append(self.pool.submit(link.call,worker_cfg))
            if not central:
                self.local=Replica(cfg)
                self.stack.callback(self.local.close)
            self.members=[self.local.identity,*(f.result() for f in starts)]
            if any(member.get("precision", "fp32") != precision for member in self.members):
                raise ValueError("Training precision differs across ranks; install the same Lulouchi version on all Macs")
            if self.local.prepared and len({r["samples"] for r in self.members}) != 1:
                raise ValueError("Prepared dataset lengths disagree")
            if len({r["host"] for r in self.members})!=len(self.members):
                raise ValueError("Distinct physical nodes required")
            for r in self.members:
                if r["model"]!=self.members[0]["model"] or r["manifest"]!=cfg["manifest"]:
                    raise ValueError("Initial weights or ordered dataset disagree across nodes")
        except BaseException:
            self.close()
            raise

    def prime_loaders(self,count=32):
        futures=[self.pool.submit(link.call,dict(op="prime_loader",count=count)) for link in self.links]
        return [self.local.prime_loader(count),*(f.result() for f in futures)]

    def clear_trial_cache(self, seed=None):
        request = dict(op="clear_trial_cache", seed=seed)
        futures = [self.pool.submit(link.call, request) for link in self.links]
        return [self.local.clear_trial_cache(seed), *(f.result().get("cleanup") for f in futures)]

    def finish_benchmark(self):
        futures = [self.pool.submit(link.call, {"op": "finish_benchmark"}) for link in self.links]
        return [self.local.finish_benchmark(), *(f.result()["cleanup"] for f in futures)]

    def configure(self,shards,micro,limit,offset=0):
        self.shards=list(shards)
        self.position=offset
        self.micro=micro
        for node, size in zip([self.local_node, *(link.name for link in self.links)], micro, strict=True):
            if node in self.micro_limits and size > self.micro_limits[node]:
                raise ValueError(f"{node} microbatch {size} exceeds the configured limit {self.micro_limits[node]}")
        def plan(i):
            fields = dict(shards=shards,rank=i,micro=micro[i],limit=limit)
            if offset:
                fields["offset"] = offset
            return fields
        futures=[self.pool.submit(link.call,dict(op="configure",plan=plan(i))) for i,link in enumerate(self.links,1)]
        self.remote_iterators = []
        if self.data_source == "coordinator":
            for i in range(1, len(self.links) + 1):
                sampler = ShardSampler()
                sampler.configure(shards, i, micro[i], limit)
                sampler.offset = offset
                # Independent, ordered iterators share the controller's dataset and collator.
                loader = DataLoader(self.local.loader.dataset, batch_sampler=sampler,
                                    collate_fn=self.local.loader.collate_fn,
                                    num_workers=self.local.loader.num_workers,
                                    generator=torch.Generator().manual_seed(0))
                self.remote_iterators.append(iter(loader))
        self.local.configure(**plan(0))
        for f in futures:f.result()

    def model_packet(self, *, force=False):
        weights=pack_tensors(self.local.params) if self.links or force else []
        buffers=self.local.buffers() if self.links or force else {}
        other_buffers = {}
        if (self.links or force) and self.local.prepared:
            tracked = {id(t) for layer in self.local.bn.values()
                       for t in (layer.running_mean, layer.running_var, layer.num_batches_tracked)}
            other_buffers = {name: b.detach().cpu() for name, b in self.local.model.named_buffers()
                             if id(b) not in tracked}
        packet = dict(weights=weights, buffers=buffers, other_buffers=other_buffers)
        if buffers and self.local.prepared:
            packet["bn_config"] = _bn_config(self.local.bn)
        return packet

    def backward(self):
        if not self.local.prepared or not self.local.spec.checked:
            return self._backward()
        if getattr(self, "_denominator_failed", False):
            raise LossDenominatorError("Reopen the failed group from the last committed update")
        # Native forwards may update buffers such as BatchNorm even before optimizer.step.
        buffers = [(b, b.detach().clone()) for b in self.local.model.buffers()]
        try:
            return self._backward()
        except LossDenominatorError:
            self._denominator_failed = True
            with torch.no_grad():
                for b, original in buffers:
                    b.copy_(original)
            self.local.model.zero_grad(set_to_none=True)
            raise

    def _backward(self):
        t=time.perf_counter()
        total=sum(self.shards)
        packet=self.model_packet()
        buffers=packet["buffers"]
        packed=time.perf_counter()
        futures = []
        source_read_s = 0.
        upstream_reads = {}
        for rank, link in enumerate(self.links, 1):
            message = dict(packet, op="step", total=total)
            if self.remote_iterators:
                start = time.perf_counter()
                batches = math.ceil(self.shards[rank] / self.micro[rank])
                message["batches"] = [next(self.remote_iterators[rank - 1]) for _ in range(batches)]
                upstream_reads[rank] = time.perf_counter() - start
                source_read_s += upstream_reads[rank]
            futures.append(self.pool.submit(link.step, message, packed))
        ceilings = {}
        try:
            local=self.local.compute(total)
        except ProbeCeilingExceeded as exc:
            ceilings[0] = exc
        except LossDenominatorError:
            wait(futures)
            raise
        before=time.perf_counter()
        if futures:wait(futures)
        arrived=time.perf_counter()
        if ceilings or getattr(self.local, "probe_only", False):
            # Drain every request first. A hard failure always wins, otherwise
            # identify all affected ranks by link order, including older workers.
            for rank, future in enumerate(futures, 1):
                error = future.exception()
                if isinstance(error, ProbeCeilingExceeded):
                    ceilings[rank] = error
                elif error is not None:
                    raise error
            if ceilings:
                raise ProbeCeilingExceeded(" | ".join(map(str, ceilings.values())), ranks=tuple(ceilings),
                                          evidence=[dict(item, rank=i) for i, err in ceilings.items()
                                                    for item in err.evidence])
        local["gradient_ready_s"] = local["gradient_delivery_s"] = before - packed
        rows=[local]
        remote_buffers = []
        for i,f in enumerate(futures,1):
            try:
                reply=f.result()
            except (OSError, EOFError, RuntimeError) as exc:
                if self.links[i-1] is getattr(self, "trial_link", None):
                    from .core.elastic import CandidateLost
                    raise CandidateLost(f"Candidate gradient failed: {exc}") from exc
                raise
            remote_buffers.append(reply.pop("buffers"))
            if i in upstream_reads:
                reply["row"]["coordinator_read_s"] = upstream_reads[i]
            rows.append(reply["row"])
            for param,grad in zip(self.local.params,unpack_tensors(reply.pop("grads"),len(self.local.params),"mps"),strict=True):
                if grad is not None:
                    if param.grad is None:
                        param.grad = grad
                    else:
                        param.grad.add_(grad)
        units = sum(r.get("loss_units", r["count"]) for r in rows)
        receipt = {}
        if self.local.prepared and self.local.spec.checked:
            for i, row in enumerate(rows):
                try:
                    verify_units(row.get("expected_loss_units"), row.get("loss_units"))
                except LossDenominatorError as exc:
                    raise LossDenominatorError(f"Rank {i}: {exc}") from exc
            receipt["expected_loss_units"] = sum(row["expected_loss_units"] for row in rows)
            verify_units(receipt["expected_loss_units"], units)
            if units == 0:
                raise LossDenominatorError("Global loss denominator is zero; update not applied")
        if not units:
            raise ValueError("Global loss denominator is zero; update not applied")
        if units != total:
            for param in self.local.params:
                if param.grad is not None:
                    param.grad.mul_(total / units)
        if self.local.precision == "bf16":
            torch.nn.utils.get_total_norm(
                (p.grad for p in self.local.params if p.grad is not None),
                norm_type=math.inf, error_if_nonfinite=True,
            )
        if buffers or any(remote_buffers):
            self.local.check_bn_config(packet)
            _merge_bn_buffers(self.local.bn, buffers, remote_buffers)
        torch.mps.synchronize()
        if [r["count"] for r in rows]!=self.shards:
            raise RuntimeError("Delivered shard sizes differ from plan")
        if self.local.audit_positions:
            expected = self.position
            for rank in rows:
                if (rank.get("sample_start"), rank.get("sample_stop")) != (expected, expected+rank["count"]):
                    raise RuntimeError("The active ranks did not cover a contiguous manifest batch")
                expected += rank["count"]
            self.position = expected
        if getattr(self.local, "audit_numerics", False):
            receipt["numerics"] = update_audit(self.local.model, self.local.bn)
        last_delivery = max(r["gradient_delivery_s"] for r in rows)
        for rank in rows:
            rank["wait_after_delivery_s"] = last_delivery - rank["gradient_delivery_s"]
        return dict(**receipt,ranks=rows,weight_pack_s=packed-t,sync_wait_s=arrived-before,
                    coordinator_read_remote_s=source_read_s,loss_units=units,
                    delivery_spread_s=max(r["wait_after_delivery_s"] for r in rows),
                    gradient_merge_s=time.perf_counter()-arrived,
                    loss=sum(r["loss_sum"] for r in rows)/units)

    def close(self):
        self.stack.close()


# Compatibility for experiment scripts written before 0.6.
FixedGroup = ActiveGroup


if __name__=="__main__":
    worker()
