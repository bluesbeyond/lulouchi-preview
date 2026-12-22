"""Standalone two-host verification. CPU transport by default, bounded synthetic MPS on request."""
import argparse
import atexit
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

from . import __build__, __version__
from .ssh import ssh_args, worker_deadline


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True, file=sys.stderr)


def restrict(host=None):
    """Audit Python network and child-process calls for this checker process only."""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ.pop("LULOUCHI_RUN_DIR", None)
    os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
    counts = dict(socket_attempts=0, ssh=0, blocked=0)
    role = "controller" if host else "worker"

    def audit(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            counts["socket_attempts"] += 1
        elif event == "subprocess.Popen":
            executable, argv = args[:2]
            if executable in ("/usr/bin/caffeinate", "/usr/sbin/sysctl", "/usr/bin/sw_vers", "/usr/bin/uname"):
                return
            if host and executable == "ssh" and argv[-2] == host:
                counts["ssh"] += 1
                return
        elif event not in ("os.system", "os.exec", "os.posix_spawn"):
            return
        counts["blocked"] += 1
        raise PermissionError(f"Unexpected operation during pair check ({event})")

    sys.addaudithook(audit)
    atexit.register(lambda: emit("python_audit", role=role, **counts))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    emit("start", role=role, pid=os.getpid(), version=__version__, build=__build__, torch=str(torch.__version__))
    return counts


def cpu_worker():
    from .wire import receive, send
    from .batch_tree import compact_wire_tensor
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    x = receive(reader).requires_grad_()
    y = x.square()
    send(writer, dict(output=compact_wire_tensor(y), version=__version__, build=__build__))
    y.backward(receive(reader))
    send(writer, compact_wire_tensor(x.grad))


def cpu_check(node):
    import torch
    from .batch_tree import compact_wire_tensor
    from .core.torch import split_batch
    from .wire import receive, send

    cmd = shlex.join([node["python"], "-I", "-B", "-m", "lulouchi.pair_check", "--worker"])
    with subprocess.Popen([*ssh_args(node), cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        with worker_deadline(proc, node["host"], 45):
            try:
                x = torch.arange(48.).reshape(-1, 1)[:8].requires_grad_()
                a, b = split_batch(x, 2, [5, 3])
                send(proc.stdin, compact_wire_tensor(b))
                response = receive(proc.stdout)
                if response["version"] != __version__ or response.get("build") != __build__:
                    raise RuntimeError("Version mismatch")
                y = torch.cat([a.square(), response["output"].requires_grad_()])
                loss = (y[1::2] - y[::2]).square().mean()
                seed, = torch.autograd.grad(loss, y)
                send(proc.stdin, compact_wire_tensor(seed[5:]))
                remote_grad = receive(proc.stdout)
                reference = x.square()
                gold, = torch.autograd.grad((reference[1::2] - reference[::2]).square().mean(), x)
                torch.testing.assert_close(y, reference)
                torch.testing.assert_close(torch.cat([2*a*seed[:5], remote_grad]), gold)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Worker did not exit cleanly")
    emit("cpu_verified", shards=[5, 3], rows=8)


def stress_model():
    import torch

    class LocalFeatures(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.eye(1024))

        def forward(self, plan):
            # Generate features at each replica. Only small integer plans cross the link.
            base = torch.arange(512*1024, device=plan.device, dtype=torch.float32).reshape(1, 512, 1024)
            x = base / (512*1024) + plan.float().reshape(-1, 1, 1) / 16
            for _ in range(32):
                x = torch.relu(x @ self.weight)
            return x.mean((1, 2)).unsqueeze(1)

    return LocalFeatures()


def report(stage, rows, **details):
    keys = ("physical_bytes", "physical_free_bytes", "inactive_bytes", "speculative_bytes",
            "compressed_bytes", "wired_bytes", "file_backed_bytes", "pressure", "thermal",
            "swapins", "swapouts", "process_bytes", "driver_bytes", "tensor_bytes",
            "memory_action", "memory_action_reason", "sample_age_s")
    emit(stage, ranks=[{k: r[k] for k in keys if k in r} for r in rows], **details)


def stress(node, seconds, steps, target):
    import torch
    from .core.torch import parallelize

    config = dict(cluster=dict(workers=[dict(node, _pair_check=True)], shard_weights=[5, 3],
                               rank_microbatches=[5, 2], plan_columns=1, timeout_seconds=45),
                  training=dict(profile_steps=True, profile_layouts=True))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pair.json"
        path.write_text(json.dumps(config))
        with parallelize(stress_model(), path) as pool:
            monitor = pool.physical_memory(target=target)
            plan = torch.arange(8, dtype=torch.int32).reshape(8, 1)
            optimizer = torch.optim.AdamW(pool.parameters(), lr=1e-7)

            def check(stage, complete=False, **details):
                rows = monitor.sample(step_complete=complete)
                report(stage, rows, **details)
                if any(r["memory_action"] != "stable" or r["thermal"] != "nominal" for r in rows):
                    raise RuntimeError("Stop this check and inspect per-rank headroom and temperature")

            def iteration(phase, step):
                start = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                out = pool(plan)
                calls = pool.last_batch["calls"]
                if (pool.last_shard_sizes != (5, 3) or len(calls) != 1
                        or calls[0]["physical_calls"] != [[5], [2, 1]]):
                    raise RuntimeError("Unexpected split or physical calls")
                check("forward", phase=phase, index=step)
                loss = (out[1::2] - out[::2]).square().mean() + .01 * out.square().mean()
                loss.backward()
                if (len(pool.last_timings["remote_backward_s"]) != 1 or not torch.isfinite(loss).item()
                        or not torch.isfinite(pool.module.weight.grad).all().item()):
                    raise RuntimeError("Missing worker gradient or nonfinite result")
                optimizer.step()
                torch.mps.synchronize()
                count = int(optimizer.state[pool.module.weight]["step"].item())
                check(phase, complete=True, index=step, optimizer_step=count, seconds=time.monotonic()-start,
                      sizes=pool.last_shard_sizes, physical_calls=calls[0]["physical_calls"],
                      timings=pool.last_timings,
                      input_bytes=pool.last_layouts["sent"][0]["input_bytes"])
                return count

            check("baseline")
            stop = time.monotonic() + seconds
            warm = 0
            while time.monotonic() < stop:
                warm += 1
                iteration("stress", warm)
            for step in range(1, steps + 1):
                if iteration("measured", step) != warm + step:
                    raise RuntimeError("Optimizer cursor mismatch")
            optimizer.zero_grad(set_to_none=True)
            del optimizer
            report("before_release", pool.memory_stats(include_thermal=True))
            report("after_release", pool.memory_stats(include_thermal=True, release_cache=True, collect_garbage=True))
            emit("complete", stress_updates=warm, measured_updates=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--python", help="Absolute Python path in the worker environment")
    parser.add_argument("--bind-address")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stress-seconds", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--target", type=float, help="Per-host non-free fraction for the MPS check")
    args = parser.parse_args()
    if args.worker:
        counts = restrict()
        cpu_worker()
        if counts["blocked"]:
            raise RuntimeError("Unexpected Python operation in the worker")
        return
    if not args.host or not args.python or not Path(args.python).is_absolute():
        parser.error("Supply --host and the worker's absolute --python path")
    if not 0 <= args.stress_seconds <= 30 or not 0 <= args.steps <= 50:
        parser.error("Use 0–30 stress seconds and 0–50 measured steps")
    if (args.stress_seconds or args.steps) and (args.target is None or not 0 < args.target < .80):
        parser.error("MPS requires an explicit --target between 0 and 0.80")
    node = dict(host=args.host, python=args.python)
    if args.bind_address:
        node["bind_address"] = args.bind_address
    counts = restrict(args.host)
    cpu_check(node)
    if args.stress_seconds or args.steps:
        stress(node, args.stress_seconds, args.steps, args.target)
    if counts["blocked"]:
        raise RuntimeError("Unexpected Python operation during verification")


if __name__ == "__main__":
    main()
