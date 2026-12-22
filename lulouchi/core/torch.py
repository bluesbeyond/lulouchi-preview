import math
import os
import runpy
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ..batch_tree import TensorTree, compact_wire_tensor, rank_forward, tensor_layouts, vector_jacobian
from ..peer import Peer, bundle
from ..replay import RankReplay, validate_replay
from ..awake import prevent_idle_sleep
from ..pool_config import read_config
from ..precision import autocast, check_precision, precision_mode
from .workload import require_independent_forward
from ..wire import node_info, pack_tensors, signature, unpack_tensors


def _arrival_times(timings, phase, start, ready):
    """Local compute and peer replies use one coordinator clock, in rank order."""
    timings[phase + "_ready_s"] = [t - start if t is not None else None for t in ready]
    end = max(t for t in ready if t is not None)
    timings[phase + "_wait_s"] = [end - t if t is not None else None for t in ready]


class _BatchResult(torch.autograd.Function):
    """Launch all remote VJPs before computing the local VJP on MPS."""

    @staticmethod
    def forward(ctx, owner, graph, remotes, sizes, outputs, active, input_count, *sources):
        ctx.owner = owner
        ctx.replay = owner._replay_receipt
        ctx.profile = owner.profile_steps
        ctx.timings = owner.last_timings
        ctx.layouts = owner.last_layouts
        ctx.call_id = owner.last_batch["id"]
        ctx.index = len(owner.last_batch["calls"])
        ctx.graph = graph
        ctx.remotes = remotes
        ctx.sizes = sizes
        ctx.input_count = input_count
        ctx.save_for_backward(*sources)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*(y for y, used in zip(outputs, active) if not used))
        ctx.releases = [weakref.finalize(ctx, peer.garbage.put, ticket)
                        for peer, ticket in remotes if ticket is not None]
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        if ctx.graph is None:
            raise RuntimeError("Each pooled forward supports one backward pass")
        try:
            sources = ctx.saved_tensors
            pieces = [g.split(ctx.sizes) if g is not None else [None] * len(ctx.sizes) for g in gradients]
            seeds = list(zip(*pieces, strict=True))
            if ctx.layouts:
                ctx.layouts["gradient_seeds"] = [tensor_layouts(part) for part in seeds]
            futures = []
            if ctx.profile:
                dispatch = time.perf_counter()
            for (peer, ticket), upstream in zip(ctx.remotes, seeds[1:], strict=True):
                if ticket is None:
                    futures.append(None)
                else:
                    request = {"op": "backward", "ticket": ticket, "gradients": pack_tensors(upstream),
                               "profile": ctx.profile}
                    if ctx.layouts:
                        request["profile_layouts"] = True
                    futures.append(ctx.owner._executor.submit(peer.call, request))
            if ctx.profile:
                started = time.perf_counter()
            outputs, local_sources = ctx.graph
            local = vector_jacobian(outputs, local_sources, seeds[0])
            if ctx.profile:
                torch.mps.synchronize()
                ready = [time.perf_counter()]
                ctx.timings["local_backward_s"] = ready[0] - started
            n = ctx.input_count
            input_grads = [[g] for g in local[:n]]
            parameters = local[n:]
            for index, future in enumerate(futures):
                if future is None:
                    remote = [None] * len(sources)
                    if ctx.profile:
                        ready.append(None)
                else:
                    if ctx.profile:
                        started = time.perf_counter()
                    reply = future.result()
                    if ctx.profile:
                        ctx.timings["backward_join_s"] += time.perf_counter() - started
                        ctx.timings["remote_backward_s"].append(reply["compute_s"])
                        ctx.timings["backward_rpc"][index] = reply.get("rpc")
                        ready.append(reply.get("_arrived"))
                    if ctx.layouts:
                        ctx.layouts["workers"][index]["gradient_seeds"] = reply.get("seeds")
                    if ctx.replay is not None:
                        actual = reply.get("recomputed")
                        captured = ctx.replay["captured"][index+1]
                        if (not isinstance(actual, list) or len(actual) != len(captured)
                                or any(type(a) is not int or a not in (0, b) for a, b in zip(actual, captured))):
                            raise RuntimeError("Worker replay counts do not match its assignment")
                        ctx.replay["recomputed"][index+1] = actual
                    remote = unpack_tensors(reply["gradients"], len(sources), ctx.owner.device)
                for parts, grad in zip(input_grads, remote[:n], strict=True):
                    parts.append(grad)
                for i, grad in enumerate(remote[n:]):
                    if grad is not None:
                        parameters[i] = grad if parameters[i] is None else parameters[i] + grad
            inputs = []
            for x, parts in zip(sources[:n], input_grads, strict=True):
                if any(g is not None for g in parts):
                    inputs.append(torch.cat([g if g is not None else x.new_zeros((size, *x.shape[1:]))
                                             for size, g in zip(ctx.sizes, parts, strict=True)]))
                else:
                    inputs.append(None)
            if ctx.profile:
                _arrival_times(ctx.timings, "backward", dispatch, ready)
            if ctx.owner._trace is not None and (ctx.profile or ctx.layouts):
                ctx.owner._trace.append("pool-backward", dict(id=ctx.call_id, index=ctx.index,
                                                              timings=ctx.timings, layouts=ctx.layouts,
                                                              replay=ctx.replay))
            for release in ctx.releases:
                release.detach()
            ctx.graph = None
            return (None,) * 7 + tuple(inputs + parameters)
        except BaseException:
            ctx.owner.close()
            raise


def _version(parameter):
    if parameter.is_inference():
        return object()
    return (id(parameter), parameter._version)


def split_batch(x, count, weights):
    if weights is None:
        return torch.tensor_split(x, count, dim=0)
    active = weights[:count]
    total, batch = sum(active), x.size(0)
    bounds = [0]
    partial = 0
    for i, weight in enumerate(active[:-1], 1):
        partial += weight
        cut = (batch * partial + total // 2) // total
        bounds.append(min(batch - count + i, max(bounds[-1] + 1, cut)))
    bounds.append(batch)
    return x.split([b-a for a, b in zip(bounds, bounds[1:])], dim=0)


class _ParallelModel(torch.nn.Module):
    def __init__(self, module, path, options, *, factory=None, precision=None):
        super().__init__()
        if not isinstance(module, torch.nn.Module):
            raise TypeError("parallelize expects an instance of torch.nn.Module")
        policy = options.get("training", {}).get("preflight", {})
        if policy.get("enabled"):
            from ..train_preflight import check
            check(path, policy.get("required_free_gib"), policy.get("report"),
                  require_quiet=policy.get("require_quiet", True), purge=policy.get("purge", "auto"),
                  physical_target=options["training"].get("physical_memory_target"))
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on the controller")
        self.device = torch.device("mps")
        self.precision = selected_precision(options, precision)
        check_precision(self.precision, module)
        self.module = module.to(self.device)
        self.training = module.training
        self._peers = []
        self._closed = False
        self._lifetime = ExitStack()
        self._executor = None
        self._trace = None
        self._call_id = 0
        training = options.get("training", {})
        self.gradient_replay = training.get("gradient_replay", False)
        if type(self.gradient_replay) is not bool:
            raise ValueError("training.gradient_replay must be a boolean")
        self.profile_steps = training.get("profile_steps", False)
        self.profile_layouts = training.get("profile_layouts", False)
        if type(self.profile_steps) is not bool or type(self.profile_layouts) is not bool:
            raise ValueError("Profiling options must be booleans")
        self.last_batch = {}
        self.last_layouts = {}
        self.last_timings = {}
        nodes = options["cluster"]["workers"]
        self.shard_weights = options["cluster"].get("shard_weights")
        self.microbatch_limits = options["cluster"].get("microbatch_limits")
        if self.microbatch_limits is not None:
            from .plan import vector
            vector(self.microbatch_limits, len(nodes) + 1, "cluster.microbatch_limits")
        self._rank_count = len(nodes) + 1
        self.set_rank_microbatches(options["cluster"].get("rank_microbatches"))
        self.plan_columns = options["cluster"].get("plan_columns")
        if self.plan_columns is not None and (type(self.plan_columns) is not int or self.plan_columns < 1):
            raise ValueError("cluster.plan_columns must be a positive integer")
        if self.shard_weights is not None and (len(self.shard_weights) != len(nodes) + 1 or
                any(type(n) is not int or n < 1 for n in self.shard_weights)):
            raise ValueError("cluster.shard_weights requires one positive integer per participating Mac")
        timeout = options["cluster"].get("timeout_seconds", 120)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        hosts = [node["host"] for node in nodes]
        if len(hosts) != len(set(hosts)):
            raise ValueError("Each worker host must appear once")
        self.nodes = [dict(node_info(), precision=self.precision)]
        if nodes:
            if factory is None:
                code = bundle(module=self.module)
                setup = {"instance": True, "python": sys.version.split()[0]}
            else:
                code = bundle(path.parent / factory["file"])
                setup = {"factory": factory["factory"], "kwargs": factory.get("kwargs", {})}
            self._signature = signature(self.module)
            self._executor = ThreadPoolExecutor(max_workers=len(nodes))
            try:
                for node in nodes:
                    peer = Peer(node, code, dict(setup, precision=self.precision), timeout)
                    self._peers.append(peer)
                    if peer.info.get("precision", "fp32") != self.precision:
                        raise ValueError(f"{peer.host}: worker precision does not match the controller")
                    if peer.info["signature"] != self._signature:
                        raise ValueError(f"{peer.host}: remote factory and controller model differ in structure or dtype")
                    if factory is None:
                        peer.versions = tuple(_version(p) for p in self.module.parameters())
                    self.nodes.append({k: v for k, v in peer.info.items() if k != "signature"})
            except BaseException:
                self.close()
                raise
        try:
            self._lifetime.enter_context(prevent_idle_sleep())
            if folder := os.environ.get("LULOUCHI_RUN_DIR"):
                from ..monitoring.metrics_log import MetricsLog

                self._trace = MetricsLog(Path(folder) / "training.sqlite3")
                self._trace.append(
                    "setup", {"model_class": type(module).__qualname__, "members": self.nodes}
                )
        except BaseException:
            self.close()
            raise

    def set_rank_microbatches(self, limits):
        """Select local forward widths for future calls without changing shard ownership."""
        from .plan import vector
        if limits is not None and self.microbatch_limits is not None:
            raise ValueError("Choose rank_microbatches or microbatch_limits, not both")
        self.rank_microbatches = None if limits is None else tuple(
            vector(limits, self._rank_count, "cluster.rank_microbatches"))

    def forward(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("This lulouchi session has closed")
        self.last_batch = {}
        self.last_timings = {}
        self.last_layouts = {}
        call = TensorTree((args, kwargs))
        batch = call.batch_size()
        replay = getattr(self, "gradient_replay", False)
        if type(replay) is not bool:
            raise ValueError("training.gradient_replay must be a boolean")
        if replay and torch.is_grad_enabled():
            validate_replay(self.module)
        columns = getattr(self, "plan_columns", None)
        if columns is not None:
            plan = call.tensors[0]
            if (len(call.tensors) != 1 or call.constants or plan.dtype not in (torch.int32, torch.int64)
                    or plan.ndim not in (2, 3) or plan.shape[-1] != columns):
                raise ValueError("Expected only an integer plan [rows, (views,) columns]")
        limits = getattr(self, "microbatch_limits", None)
        width = sum(limits) if limits else batch
        if width < batch and not (replay and torch.is_grad_enabled()):
            require_independent_forward(self.module)
        calls = []
        self._call_id = getattr(self, "_call_id", 0) + 1
        self.last_batch = dict(id=self._call_id, logical_batch=batch, calls=calls)
        results = []
        for start in range(0, batch, width):
            part = call if width >= batch else TensorTree(call.rebuild(
                x[start:start + width] for x in call.tensors))
            value = self._physical_forward(part, limits or self.shard_weights)
            calls.append(dict(start=start, sizes=self.last_shard_sizes, physical_calls=self._rank_calls,
                              timings=self.last_timings,
                              layouts=self.last_layouts))
            if self._replay_receipt is not None:
                calls[-1]["replay"] = self._replay_receipt
            if width >= batch:
                break
            result = TensorTree(value)
            if results and (result.spec != results[0].spec or result.constants != results[0].constants):
                raise ValueError("Physical calls returned different output structures or metadata")
            results.append(result)
        if results:
            tensors = [torch.cat(parts) for parts in zip(*(r.tensors for r in results), strict=True)]
            value = results[0].rebuild(tensors)
            if self.profile_layouts:
                self.last_batch["output"] = tensor_layouts(tensors)
        if self._trace is not None and (self.profile_steps or self.profile_layouts):
            self._trace.append("pool-forward", self.last_batch)
        return value

    def _physical_forward(self, call, weights):
        self.last_layouts = {}
        if getattr(self, "profile_layouts", False):
            self.last_layouts = dict(input=tensor_layouts(call.tensors), shards=[], sent=[], workers=[])
        batch = call.batch_size()
        count = min(len(self.nodes), batch)
        self.last_timings = {}
        inputs = [x.to(self.device) if x.requires_grad else x for x in call.tensors]
        shards = list(zip(*(split_batch(x, count, weights) for x in inputs), strict=True))
        sizes = [part[0].size(0) for part in shards]
        if getattr(self, "profile_layouts", False):
            self.last_layouts["shards"] = [tensor_layouts(part) for part in shards]
        peers = self._peers[:count - 1]
        params = dict(self.module.named_parameters())
        futures = []
        replay = getattr(self, "gradient_replay", False) and torch.is_grad_enabled()
        self._replay_receipt = None
        self.last_shard_sizes = tuple(sizes)
        caps = getattr(self, "rank_microbatches", None) or sizes
        if not replay and (peers or caps[0] < sizes[0]):
            require_independent_forward(self.module)
        mode = self.precision if self.module.training else "fp32"
        if self.precision == "bf16" and not self.module.training:
            local_autocast = torch.autocast("mps", enabled=False)
        else:
            local_autocast = autocast(mode)
        if peers:
            if signature(self.module) != self._signature:
                raise ValueError("Model structure or dtype changed. Open a new session for the updated model.")
            if self.precision == "fp32" and torch.is_autocast_enabled("mps"):
                raise ValueError("Select precision='bf16' to use MPS autocast with workers")
            versions = tuple(_version(p) for p in params.values())
            weights = pack_tensors(params.values()) if any(p.versions != versions for p in peers) else None
            if self.profile_steps:
                self.last_timings = dict(forward_join_s=0., backward_join_s=0., remote_forward_s=[], remote_backward_s=[],
                                         forward_rpc=[], backward_rpc=[None] * len(peers))
            request = {
                "op": "forward", "grad": torch.is_grad_enabled(), "gradient_replay": replay,
                "profile": self.profile_steps,
                "input_grad": [x.requires_grad for x in inputs],
                "inference": torch.is_inference_mode_enabled(),
                "precision": mode,
                "trainable": [p.requires_grad for p in params.values()],
                "modes": [m.training for m in self.module.modules()],
                "buffers": {name: b.detach().cpu() for name, b in self.module.named_buffers()},
            }
            if self.profile_steps:
                dispatch = time.perf_counter()
            for peer, part in zip(peers, shards[1:], strict=True):
                outgoing = [compact_wire_tensor(x) for x in part]
                packet = dict(request, call=call.rebuild(outgoing), rank_microbatch=caps[len(futures)+1])
                if getattr(self, "profile_layouts", False):
                    packet["profile_layouts"] = True
                    self.last_layouts["sent"].append(dict(rank=len(futures)+1, tensors=tensor_layouts(outgoing),
                                                         input_bytes=sum(t.numel()*t.element_size() for t in outgoing)))
                if peer.versions != versions:
                    packet["weights"] = weights
                futures.append(self._executor.submit(peer.call, packet))
        try:
            if peers and self.profile_steps:
                started = time.perf_counter()
            local_inputs = [x.to(self.device) for x in shards[0]]
            if peers and torch.is_grad_enabled():
                local_inputs = [x.detach().requires_grad_(x.requires_grad) for x in local_inputs]
                local_params = {name: p.detach().requires_grad_(p.requires_grad) for name, p in params.items()}
                def invoke(*a, **k):
                    return torch.func.functional_call(self.module, local_params, a, k)
            else:
                invoke = self.module
            if replay:
                invoke = RankReplay(self.module, local_params if peers else params,
                                    dict(self.module.named_buffers()), mode)
            with local_autocast:
                value, calls, traces = rank_forward(call, local_inputs, invoke, caps[0], layouts=bool(self.last_layouts))
            self._rank_calls = [calls]
            if replay:
                self._replay_receipt = dict(captured=self._rank_calls,
                                            recomputed=[invoke.completed] + [[] for _ in peers])
            result = TensorTree(value)
            result.batch_size(sizes[0])
            if self.last_layouts:
                self.last_layouts["local"] = dict(chunks=traces, input=tensor_layouts(local_inputs),
                                                  output=tensor_layouts(result.tensors))
            if not peers:
                if getattr(self, "profile_layouts", False):
                    self.last_layouts["output"] = tensor_layouts(result.tensors)
                return value
            if self.profile_steps:
                torch.mps.synchronize()
                ready = [time.perf_counter()]
                self.last_timings["local_forward_s"] = ready[0] - started
            pieces = [[y.detach()] for y in result.tensors]
            active = [y.requires_grad for y in result.tensors]
            remotes = []
            for peer, future, size in zip(peers, futures, sizes[1:], strict=True):
                if self.profile_steps:
                    started = time.perf_counter()
                reply = future.result()
                if self.profile_steps:
                    self.last_timings["forward_join_s"] += time.perf_counter() - started
                    self.last_timings["remote_forward_s"].append(reply["compute_s"])
                    self.last_timings["forward_rpc"].append(reply.get("rpc"))
                    ready.append(reply.get("_arrived"))
                cap = caps[len(self._rank_calls)]
                calls = reply.get("physical_calls")
                if calls != [min(cap, size-start) for start in range(0, size, cap)]:
                    raise RuntimeError(f"{peer.host}: unexpected physical forward sizes")
                self._rank_calls.append(calls)
                peer.versions = versions
                if getattr(self, "profile_layouts", False):
                    self.last_layouts["workers"].append(dict(rank=len(remotes)+1, ticket=reply["ticket"],
                                                            layout=reply.get("layouts")))
                remote = TensorTree(reply["output"])
                remote.batch_size(size)
                if remote.spec != result.spec or remote.constants != result.constants:
                    raise ValueError("All replicas must return the same output structure and metadata")
                remotes.append((peer, reply["ticket"]))
                for i, (y, grad) in enumerate(zip(remote.tensors, reply["active"], strict=True)):
                    if mode == "bf16" and y.dtype != result.tensors[i].dtype:
                        raise RuntimeError(f"{peer.host}: BF16 forward output dtype differs from the controller")
                    pieces[i].append(y.to(self.device))
                    active[i] |= grad
            if self.profile_steps:
                _arrival_times(self.last_timings, "forward", dispatch, ready)
            if self.last_layouts:
                self.last_layouts["gather_inputs"] = [tensor_layouts(parts) for parts in pieces]
            combined = [torch.cat(parts) for parts in pieces]
            if torch.is_grad_enabled() and any(active):
                graph = (result.tensors, [*local_inputs, *local_params.values()])
                combined = _BatchResult.apply(self, graph, remotes, sizes, combined, active,
                                              len(inputs), *inputs, *params.values())
            if getattr(self, "profile_layouts", False):
                self.last_layouts["output"] = tensor_layouts(combined)
            return result.rebuild(combined)
        except BaseException:
            self.close()
            raise

    def physical_memory(self, *, target, stop_free=.20, window=5, hits=3,
                        seconds=3., recovery_steps=5, max_age=3.):
        """Create an opt-in monitor. Poll it at safe points in the training loop."""
        from ..physical_memory import PhysicalMemory
        return PhysicalMemory(self, target, stop_free, window, hits, seconds, recovery_steps, max_age)

    def memory_stats(self, target=None, *, include_thermal=False, release_cache=False,
                     collect_garbage=False, physical_target=None, stop_free=.20):
        """Sample all ranks. Ordinary sampling leaves allocator settings unchanged."""
        from ..train_memory import driver_reserve, sample
        if collect_garbage and not release_cache:
            raise ValueError("Garbage collection requires release_cache=True")
        request = {"op": "memory", "target": target, "include_thermal": include_thermal}
        if physical_target is not None:
            if target is not None or not 0 < physical_target < 1 - stop_free < 1:
                raise ValueError("Invalid or conflicting physical memory target")
            request.update(physical_target=physical_target, stop_free=stop_free)
        if release_cache:
            request["release_cache"] = True
        if collect_garbage:
            request["collect_garbage"] = True
        # This clock belongs to the coordinator. Never subtract clocks on different Macs.
        poll_id = request["poll_id"] = time.monotonic_ns()
        # The allocator is shared by all monitors of this pool. Carry each
        # rank's own reserve across monitor replacement and cleanup samples.
        prior = getattr(self, "_physical_reserves", None) if physical_target is not None else None
        futures = [
            self._executor.submit(peer.call, dict(request, previous_reserve=prior[i]) if prior else request)
            for i, peer in enumerate(self._peers, 1)
        ]
        local = sample(target, include_thermal=include_thermal, release_cache=release_cache,
                       collect_garbage=collect_garbage, physical_target=physical_target, stop_free=stop_free,
                       previous_reserve=prior[0] if prior else None)
        rows = [dict(local, poll_id=poll_id), *(f.result() for f in futures)]
        if any(row.get("poll_id") != poll_id for row in rows):
            raise RuntimeError("Stale memory reply from another poll")
        if physical_target is not None:
            guards = [driver_reserve(row, prior[i] if prior else None) for i, row in enumerate(rows)]
            for row, guard in zip(rows, guards, strict=True):
                pending = guard["pending_driver_bytes"]
                if prior and (row.get("pending_driver_bytes") != pending or
                              not row["driver_bytes"] < row["allocator_budget_bytes"] <= guard["budget"]):
                    raise RuntimeError("Missing or inconsistent allocator reserve receipt")
                row["pending_driver_bytes"] = pending
                row["planning_margin_bytes"] = row["physical_margin_bytes"] - pending
            self._physical_reserves = guards
        return rows

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            for peer in self._peers:
                peer.close()
        finally:
            self._lifetime.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def training_config(config):
    selected = config if config is not None else os.environ.get("LULOUCHI_TRAIN_CONFIG")
    if not selected:
        raise ValueError("Use lulouchi train run CONFIG, or pass config to parallelize/open_pool")
    return Path(selected).expanduser()


def options_for(path):
    options = read_config(path)
    if "prepare" in options:
        from ..prepare.project import Project
        from ..prepare.session import prepared_config
        _, options = prepared_config(Project(path))
    return options


def selected_precision(options, override=None):
    if override is None:
        override = os.environ.get("LULOUCHI_TRAIN_PRECISION", options.get("training", {}).get("precision", "fp32"))
    return precision_mode(override)


def parallelize(module, config=None, *, precision=None):
    """Shard a model whose forward is sample-independent. Use parallelize_layers for coupled models."""
    path = training_config(config)
    return _ParallelModel(module, path, options_for(path), precision=precision)


def open_pool(config=None, *, precision=None):
    """Build the configured model and open its MPS replicas on all selected Macs."""
    path = training_config(config)
    options = options_for(path)
    model = options.get("model")
    if model is None:
        raise ValueError("open_pool requires [model]; pass an existing nn.Module to parallelize instead")
    namespace = runpy.run_path(str(path.parent / model["file"]))
    module = namespace[model["factory"]](**model.get("kwargs", {}))
    return _ParallelModel(module, path, options, factory=model, precision=precision)
