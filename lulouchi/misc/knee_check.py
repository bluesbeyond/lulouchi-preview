"""Fixed-work, rank-local chunk comparison for the 0.8.1 wheel.

Use --cpu-only for a small correctness check. The two-Mac path needs two idle
hosts, matched wheels and a trusted SSH connection. Capture stderr as JSONL.
The model keeps all chunk graphs until one global loss and backward. The
prepared-fit microbatch path uses a different execution model.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import lulouchi
from lulouchi.pair_check import emit, report, restrict


ROWS, TOKENS, WIDTH, DEPTH, SLOTS = 8, 4096, 1024, 64, 16
SPLIT = (5, 3)
CAPS = ((3, 2), (4, 2), (5, 2), (3, 3), (5, 3))
ORDER = CAPS + CAPS[::-1]
STEPS = 5


def plan_for(torch, block, slot):
    # Reader inputs contain only a window identifier, slot and global row.
    return (torch.arange(ROWS, dtype=torch.int32) + block * 1024 + slot * ROWS).reshape(ROWS, 1)


def objective(result):
    return (result[1::2] - result[::2]).square().mean() + .01 * result.square().mean()


def build_model(torch, tokens=TOKENS, width=WIDTH, depth=DEPTH):
    class Features(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.eye(width, dtype=torch.float32))
            self.cache = None
            self.meter = None
            self.calls = []

        def prepare(self, n):
            import mmap
            import numpy as np

            if self.cache is not None or n not in SPLIT:
                raise RuntimeError("Unexpected prefetch state")
            self.n = n
            self.sample_size = n * tokens * width
            self.cache = mmap.mmap(-1, SLOTS * self.sample_size * 4,
                                   flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
            bank = np.ndarray((SLOTS, n, tokens, width), np.float32, buffer=self.cache)
            base = np.arange(tokens * width, dtype=np.float32).reshape(tokens, width)
            base *= 1. / (tokens * width)
            for slot in range(SLOTS):
                bank[slot] = base + slot / 128.
            del bank, base

        def maintenance(self, op, n):
            import os
            from lulouchi.monitoring.probe_load import Bandwidth, bandwidth_delta

            if torch.is_grad_enabled():
                raise RuntimeError("Control operation during backward tracking")
            torch.mps.synchronize()
            if op == -1:
                self.prepare(n)
                self.meter = Bandwidth()
            elif op == -2:
                if len(self.calls) != 1:
                    raise RuntimeError("Expected one warmup")
                self.begin_reading = self.meter.snapshot()
                self.start = time.monotonic()
            elif op == -3:
                finished = time.monotonic()
                current = self.meter.snapshot()
                first = self.begin_reading
                metrics = bandwidth_delta(first, current)
                if "dram_bytes" in metrics:
                    metrics["read_bytes"], metrics["write_bytes"] = [
                        a - b for a, b in zip(current[1][0], first[1][0])]
                block = self.calls[0][0]
                if [entry[:2] for entry in self.calls] != [(block, i) for i in range(STEPS)]:
                    raise RuntimeError("Unexpected block or slot order")
                receipt = dict(event="counter", block=block, rank=SPLIT.index(n),
                               sampled_s=finished-self.start, chunks=[c[2] for c in self.calls],
                               **metrics)
                # A single short metadata line on the existing diagnostic stream.
                os.write(2, (json.dumps(receipt, allow_nan=False) + "\n").encode())
                self.calls.clear()
            elif op == -4:
                self.meter.close()
                self.cache.close()
                if not self.cache.closed:
                    raise RuntimeError("Prefetch mapping still open")
                self.cache = None
            else:
                raise ValueError("Unknown control operation")
            return self.weight[0, :16].sum().expand(n, 1).clone()

        def forward(self, plan):
            import numpy as np

            n = plan.shape[0]
            code = int(plan[0, 0].item())
            if code < 0:
                return self.maintenance(code, n)
            block, low = divmod(code, 1024)
            slot, first = divmod(low, ROWS)
            offset = first - (0 if self.n == SPLIT[0] else SPLIT[0])
            if slot >= STEPS or offset < 0 or offset + n > self.n:
                raise RuntimeError("Changed rank layout or plan")
            if offset == 0:
                self.calls.append((block, slot, []))
            if self.calls[-1][:2] != (block, slot) or sum(self.calls[-1][2]) != offset:
                raise RuntimeError("Out-of-order physical call")
            self.calls[-1][2].append(n)
            source = np.ndarray((n, tokens, width), np.float32, buffer=self.cache,
                                offset=(slot * self.sample_size + offset * tokens * width) * 4)
            x = torch.from_numpy(source.copy()).to(plan.device)
            del source
            x = x + plan.remainder(ROWS).float().reshape(-1, 1, 1) / 16.
            for _ in range(depth):
                x = torch.relu(x @ self.weight)
            return x.mean(dim=(1, 2)).unsqueeze(1)

    return Features()


def cpu_test():
    """Check both ranks against one small, unsplit CPU reference for all caps."""
    import torch
    from lulouchi.batch_tree import TensorTree, rank_forward
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tokens, width, depth = 16, 32, 3
    left, right = (build_model(torch, tokens, width, depth) for _ in SPLIT)
    left.prepare(5)
    right.prepare(3)
    try:
        for block, caps in enumerate(ORDER):
            gold = torch.nn.Parameter(torch.eye(width))
            left.weight = torch.nn.Parameter(torch.eye(width))
            right.weight = left.weight
            opt = torch.optim.AdamW([left.weight], lr=1e-7)
            ref = torch.optim.AdamW([gold], lr=1e-7)
            for slot in range(STEPS):
                opt.zero_grad(set_to_none=True)
                ref.zero_grad(set_to_none=True)
                shards = plan_for(torch, block, slot).split(SPLIT)
                result = torch.cat([rank_forward(TensorTree(((x,), {})), [x], net, cap)[0]
                                    for x, net, cap in zip(shards, (left, right), caps, strict=True)])
                x = torch.arange(tokens * width).float().reshape(1, tokens, width)
                x = x / (tokens * width) + slot / 128. + torch.arange(ROWS).reshape(-1, 1, 1) / 16.
                for _ in range(depth):
                    x = torch.relu(x @ gold)
                expected = x.mean(dim=(1, 2)).unsqueeze(1)
                loss, target = objective(result), objective(expected)
                torch.testing.assert_close(result, expected)
                torch.testing.assert_close(loss, target)
                loss.backward()
                target.backward()
                torch.testing.assert_close(left.weight.grad, gold.grad)
                opt.step()
                ref.step()
                torch.testing.assert_close(left.weight, gold)
    finally:
        left.cache.close()
        right.cache.close()
    print("CPU order, output, loss, gradient and AdamW checks passed across 50 small updates.")


def run(args):
    if lulouchi.__version__ != "0.8.1":
        raise RuntimeError("Use the 0.8.1 wheel on both Macs")
    worker = dict(host=args.host, python=args.python, _pair_check=True)
    if args.bind_address:
        worker["bind_address"] = args.bind_address
    audit = restrict(args.host)
    import torch
    from lulouchi import parallelize

    config = dict(cluster=dict(workers=[worker], shard_weights=list(SPLIT), plan_columns=1,
                               timeout_seconds=30), training=dict(profile_steps=True, profile_layouts=True))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pool.json"
        path.write_text(json.dumps(config))
        with parallelize(build_model(torch), path, precision="fp32") as pool:
            monitor = pool.physical_memory(target=.65, stop_free=.20)
            param = pool.module.weight
            original = torch.eye(WIDTH, dtype=torch.float32)

            def sample(event, *, done=False, trim=False, **meta):
                rows = monitor.sample(step_complete=done, release_cache=trim, collect_garbage=trim)
                report(event, rows, allocator_budget_bytes=[r["allocator_budget_bytes"] for r in rows], **meta)
                if any(r["thermal"] != "nominal" or r["memory_action"] != "stable"
                       or r["physical_free_fraction"] <= .35 for r in rows):
                    raise RuntimeError("Unsafe or incomplete observation")
                return rows

            @torch.no_grad()
            def control(code):
                pool.set_rank_microbatches(None)
                result = pool(torch.full((ROWS, 1), code, dtype=torch.int32)).cpu()
                if tuple(pool.last_shard_sizes) != SPLIT or result.shape != (ROWS, 1):
                    raise RuntimeError("Control call changed layout")
                torch.testing.assert_close(result, result[0:1].expand_as(result))

            def update(opt, block, caps, slot):
                begin = time.monotonic()
                meta = dict(block=block, index=slot, caps=caps,
                            phase="warmup" if slot == 0 else "measured")
                opt.zero_grad(set_to_none=True)
                pool.set_rank_microbatches(list(caps))
                result = pool(plan_for(torch, block, slot))
                meta["physical_calls"] = pool.last_batch["calls"][0]["physical_calls"]
                wire = pool.last_layouts["sent"][0]["input_bytes"]
                if tuple(pool.last_shard_sizes) != SPLIT or len(pool.last_batch["calls"]) != 1 or wire != 12:
                    raise RuntimeError("Changed outer split or unexpected plan payload")
                sample("forward", **meta)
                loss = objective(result)
                loss.backward()
                if (not torch.isfinite(loss).item() or param.grad is None
                        or not torch.isfinite(param.grad).all().item()
                        or not (param.grad.abs().max() > 0).item()
                        or len(pool.last_timings["remote_backward_s"]) != 1):
                    raise RuntimeError("Invalid or missing gradient")
                opt.step()
                torch.mps.synchronize()
                cursor = int(opt.state[param]["step"].item())
                if cursor != slot + 1:
                    raise RuntimeError("Optimizer cursor mismatch")
                del loss, result
                sample("step", done=True, input_bytes=wire, sizes=SPLIT, optimizer_step=cursor,
                       timings=pool.last_timings, seconds=time.monotonic()-begin, **meta)

            initial = sample("baseline", tokens=TOKENS, width=WIDTH, depth=DEPTH, slots=SLOTS,
                             precision="fp32", schedule=ORDER,
                             controller_build=getattr(lulouchi, "__build__", None))
            if any(r["physical_bytes"] < 128 * 2**30 or r["physical_free_bytes"] < 64 * 2**30
                   or r["physical_free_fraction"] < .55 or
                   r["allocator_budget_bytes"] - r["driver_bytes"] < 16 * 2**30 for r in initial):
                raise RuntimeError("Insufficient headroom")
            control(-1)
            sample("ready", cache_bytes=[n*TOKENS*WIDTH*SLOTS*4 for n in SPLIT])
            for block, caps in enumerate(ORDER):
                with torch.no_grad():
                    param.copy_(original)
                torch.mps.synchronize()
                sample("reset", block=block, caps=caps, trim=True)
                opt = torch.optim.AdamW(pool.parameters(), lr=1e-7)
                update(opt, block, caps, 0)
                # The boundary call sends the warmup weights to the replica.
                # Each block therefore has the same lighter first timed frame.
                control(-2)
                start = time.monotonic()
                at = time.time()
                for slot in range(1, STEPS):
                    update(opt, block, caps, slot)
                end = time.time()
                elapsed = time.monotonic()-start
                control(-3)
                emit("window", block=block, caps=caps, start=at, end=end, elapsed_s=elapsed)
                opt.zero_grad(set_to_none=True)
                del opt
            control(-4)
            sample("release", trim=True)
            emit("complete", windows=len(ORDER), updates=len(ORDER)*STEPS,
                 measured_updates=len(ORDER)*(STEPS-1), fixed_split=SPLIT)
    if audit["blocked"] or audit["socket_attempts"] or audit["ssh"] != 1:
        raise RuntimeError("Unexpected Python network or process activity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--python")
    parser.add_argument("--bind-address")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.cpu_only:
        cpu_test()
    else:
        if not args.host or not args.python or not Path(args.python).is_absolute():
            parser.error("Supply --host and the absolute --python path")
        run(args)
