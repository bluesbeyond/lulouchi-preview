"""Validate and summarize an offline knee_check.py JSONL capture.

Optional rank files contain JSONL machine samples with 'adjusted' (epoch
seconds aligned to the controller clock), 'gpu' and 'cpu' (percent).
Omit both files if unavailable. Do not compare different counter units.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median


SPLIT = [5, 3]
CAPS = [[3, 2], [4, 2], [5, 2], [3, 3], [5, 3]]
ORDER = CAPS + CAPS[::-1]


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    with Path(path).open() as file:
        return [json.loads(line) for line in file if line.lstrip().startswith("{")]


def validate(events):
    def group(name):
        return [r for r in events if r["event"] == name]

    start = group("start")
    require(sorted(r["role"] for r in start) == ["controller", "worker"]
            and len({r["version"] for r in start}) == 1
            and start[0]["version"] in ("0.8.0rc1", "0.8.1rc1", "0.8.1rc2", "0.8.1")
            and len({r["torch"] for r in start}) == 1, "Mismatched versions or participants")
    audits = group("python_audit")
    require(sorted(r["role"] for r in audits) == ["controller", "worker"]
            and all(r["ssh"] == int(r["role"] == "controller")
                    and not r["blocked"] and not r["socket_attempts"] for r in audits), "Failed audit")
    baseline, = group("baseline")
    build = baseline.get("controller_build")
    if build is not None:
        require(all(r.get("build") == build for r in start), "Mismatched wheel builds")
    complete, = group("complete")
    require(baseline["schedule"] == ORDER and baseline["precision"] == "fp32"
            and [baseline[k] for k in ("tokens", "width", "depth", "slots")] == [4096, 1024, 64, 16],
            "Wrong workload")
    require(complete["updates"] == 50 and complete["windows"] == 10
            and complete["measured_updates"] == 40 and complete["fixed_split"] == SPLIT,
            "Incomplete experiment")
    sequence = ["baseline", "ready"] + (["reset"] + ["forward", "step"] * 5
                + ["window"]) * 10 + ["release", "complete"]
    require([r["event"] for r in events if r["event"] not in
             ("python_audit", "counter", "start")] == sequence, "Unexpected event order")
    samples = [r for r in events if r["event"] in ("baseline", "ready", "reset", "step", "forward", "release")]
    for event in samples:
        require(len(event["ranks"]) == 2 and len(event["allocator_budget_bytes"]) == 2,
                "Incomplete memory coverage")
        for i, r in enumerate(event["ranks"]):
            require(r["memory_action"] == "stable" and r["pressure"] == 1 and r["thermal"] == "nominal"
                    and .35 < r["physical_free_bytes"]/r["physical_bytes"] <= 1
                    and 0 <= r["driver_bytes"] < event["allocator_budget_bytes"][i]
                    and 0 <= r["sample_age_s"] <= 3 and all(
                        r[k] == baseline["ranks"][i][k] for k in ("physical_bytes", "swapins", "swapouts")),
                    "Unsafe or stale memory telemetry")
    for kind in ("forward", "step"):
        for index, r in enumerate(group(kind)):
            block, slot = divmod(index, 5)
            require(r["block"] == block and r["caps"] == ORDER[block] and r["index"] == slot
                    and r["phase"] == ("measured" if slot else "warmup"), "Wrong step or candidate")
            if build is not None and build >= 3:
                expected = [[min(cap, size-k) for k in range(0, size, cap)]
                            for size, cap in zip(SPLIT, ORDER[block], strict=True)]
                require(r.get("physical_calls") == expected, "Wrong rank-local forward sizes")
            if kind == "step":
                require(r["sizes"] == SPLIT and r["optimizer_step"] == slot+1 and r["input_bytes"] == 12
                        and len(r["timings"]["remote_backward_s"]) == 1 and r["seconds"] > 0,
                        "Missing rank gradient, plan size or update")
                for phase in ("forward", "backward"):
                    t = r["timings"]
                    wait, ready = t[phase+"_wait_s"], t[phase+"_ready_s"]
                    require(len(wait) == len(ready) == 2 and all(
                        math.isclose(a, max(ready)-b, abs_tol=1e-7)
                        for a, b in zip(wait, ready)), "Inconsistent rank wait")
    previous = 0
    for block, (reset, window) in enumerate(zip(group("reset"), group("window"), strict=True)):
        require(reset["block"] == window["block"] == block and reset["caps"] == window["caps"] == ORDER[block]
                and previous < window["start"] < window["end"]
                and math.isclose(window["end"]-window["start"], window["elapsed_s"], abs_tol=.01),
                "Wrong measurement interval")
        previous = window["end"]
    require(sorted((r["block"], r["rank"]) for r in group("counter")) ==
            [(b, i) for b in range(10) for i in range(2)], "Missing or duplicate rank counter")
    for r in group("counter"):
        block, i = r["block"], r["rank"]
        cap = ORDER[block][i]
        chunks = [min(cap, SPLIT[i]-k) for k in range(0, SPLIT[i], cap)]
        require(r["chunks"] == [chunks]*5, "Actual chunks differ from plan")
        require(r["sampled_s"] > 0 and math.isfinite(r["sampled_s"]), "Invalid interval")
        if "dram_bytes" in r:
            require("dram_high_residency" not in r and r["read_bytes"]+r["write_bytes"] == r["dram_bytes"]
                    and min(r["read_bytes"], r["write_bytes"]) >= 0, "Bad byte count")
        if "dram_high_residency" in r:
            require(0 <= r["dram_high_residency"] <= 1, "Invalid residency")
    return {"controller_build": baseline.get("controller_build"),
            "updates": 50, "timed_updates": 40, "memory_samples_per_rank": len(samples),
            "torch": start[0]["torch"], "python_audits": len(audits), "worker_ssh_sessions": 1}


def distribution(values):
    """Linear interpolation between adjacent order statistics, including endpoints."""
    ordered = sorted(values)
    position = .95*(len(ordered)-1)
    lower = int(position)
    p95 = ordered[lower] + (position-lower)*(ordered[math.ceil(position)]-ordered[lower])
    return dict(median_ms=median(values), p95_ms=p95, max_ms=max(values))


def arrival(step):
    # Both entries use the controller's clock. A positive gap means the reply
    # arrived after local completion. A negative gap means it arrived earlier.
    data = step["timings"]
    out = dict(block=step["block"], index=step["index"])
    for phase in ("forward", "backward"):
        ready = data[phase+"_ready_s"]
        join = data[phase+"_join_s"]
        require(all(math.isfinite(x) and x >= 0 for x in [*ready, join]), "Bad timing")
        out[phase+"_ready_s"] = ready
        out[phase+"_gap_ms"] = 1000*(ready[1]-ready[0])
        out[phase+"_join_ms"] = 1000*join
    out["absolute_gap_sum_ms"] = abs(out["forward_gap_ms"]) + abs(out["backward_gap_ms"])
    out["join_sum_ms"] = out["forward_join_ms"] + out["backward_join_ms"]
    return out


def alignment(steps):
    details = [arrival(step) for step in steps]
    return dict(absolute_gap_sum=distribution([d["absolute_gap_sum_ms"] for d in details]),
                forward_signed=distribution([d["forward_gap_ms"] for d in details]),
                backward_signed=distribution([d["backward_gap_ms"] for d in details]),
                forward_join=distribution([d["forward_join_ms"] for d in details]),
                backward_join=distribution([d["backward_join_ms"] for d in details]),
                join_sum=distribution([d["join_sum_ms"] for d in details]),
                steps=details)


def summarize(events, samples=None):
    result = validate(events)
    timed = [e for e in events if e["event"] in ("step", "forward") and e["phase"] == "measured"]
    windows = [e for e in events if e["event"] == "window"]
    counts = {(e["block"], e["rank"]): e for e in events if e["event"] == "counter"}
    if samples is not None:
        require(len(samples) == 2, "Expected two external streams")
        for stream in samples:
            require(all(0 <= s["gpu"] <= 100 and 0 <= s["cpu"] <= 100 for s in stream)
                    and all(a["adjusted"] < b["adjusted"] for a,b in zip(stream, stream[1:])),
                    "Bad external samples")

    def aggregate(blocks):
        selected = [windows[b] for b in blocks]
        duration = sum(w["elapsed_s"] for w in selected)
        measurements = [e for e in timed if e["block"] in blocks]
        steps = [e for e in measurements if e["event"] == "step"]
        n = len(steps)
        ranks = []
        for i, local in enumerate(SPLIT):
            counters = [counts[b, i] for b in blocks]
            elapsed = sum(c["sampled_s"] for c in counters)
            rows = [e["ranks"][i] for e in measurements]
            stats = dict(chunks=counters[0]["chunks"][0], local_rows=n*local, counter_s=elapsed,
                         min_allocator_budget_bytes=min(e["allocator_budget_bytes"][i] for e in measurements),
                         max_driver_budget_fraction=max(e["ranks"][i]["driver_bytes"]/e["allocator_budget_bytes"][i]
                                                        for e in measurements),
                         min_free_fraction=min(r["physical_free_bytes"]/r["physical_bytes"] for r in rows))
            for key in ("driver_bytes", "tensor_bytes", "process_bytes"):
                stats["peak_"+key] = max(r[key] for r in rows)
            for key in ("inactive_bytes", "speculative_bytes", "compressed_bytes"):
                if all(key in r for r in rows):
                    stats["peak_"+key] = max(r[key] for r in rows)
            for phase in ("forward", "backward"):
                service = []
                for t in steps:
                    times = t["timings"]
                    if i == 0:
                        value = times.get("local_"+phase+"_s")
                    else:
                        remote = times.get("remote_"+phase+"_s", [])
                        value = remote[0] if len(remote) == 1 else None
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        service.append(value)
                stats["median_"+phase+"_ms"] = 1000*median(service) if len(service) == n else None
            waits = [t["timings"]["forward_wait_s"][i]+t["timings"]["backward_wait_s"][i] for t in steps]
            stats.update(mean_wait_ms=1000*mean(waits), median_wait_ms=1000*median(waits))
            # Each counter brackets all timed updates plus a small control-call boundary.
            aligned = all(.8 <= w["elapsed_s"]/c["sampled_s"] <= 1.25
                          for w,c in zip(selected, counters))
            stats["counter_aligned"] = aligned
            if aligned and all("dram_bytes" in c for c in counters):
                for key in ("dram_bytes", "read_bytes", "write_bytes"):
                    total = sum(c[key] for c in counters)
                    stats[key+"_per_sec"] = total/elapsed
                    stats[key+"_per_local_row"] = total/(n*local)
            elif aligned and all("dram_high_residency" in c for c in counters):
                stats["dram_high_residency"] = sum(
                    c["dram_high_residency"]*c["sampled_s"] for c in counters)/elapsed
            if samples is not None:
                ext = [s for s in samples[i] if any(w["start"] <= s["adjusted"] < w["end"] for w in selected)]
                stats["gpu_samples"] = len(ext)
                if ext:
                    stats["gpu_mean_pct"] = mean(s["gpu"] for s in ext)
                    stats["gpu_median_pct"] = median(s["gpu"] for s in ext)
                    stats["cpu_mean_pct"] = mean(s["cpu"] for s in ext)
            ranks.append(stats)
        return dict(blocks=blocks, caps=ORDER[blocks[0]], timing=alignment(steps), timed_steps=n, seconds=duration,
                    rows_per_second=n*sum(SPLIT)/duration, median_step_ms=1000*median(s["seconds"] for s in steps),
                    ranks=ranks)

    result["windows"] = [dict(aggregate([i]), start=w["start"], end=w["end"]) for i,w in enumerate(windows)]
    result["candidates"] = [aggregate([i,9-i]) for i in range(5)]
    result["timing_notes"] = (
        "Each signed gap is worker reply minus local completion on the controller clock. "
        "The primary metric is the median of abs(forward gap) + abs(backward gap) per timed update. "
        "P95 uses linear interpolation at 0.95 * (n - 1). Join measures time in future.result()."
    )
    ordered = sorted(result["candidates"], key=lambda c: (
        c["timing"]["absolute_gap_sum"]["median_ms"], c["timing"]["absolute_gap_sum"]["p95_ms"]))
    result["caps_by_alignment"] = [c["caps"] for c in ordered]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--samples", nargs=2, type=Path, metavar=("CONTROLLER", "WORKER"))
    args = parser.parse_args()
    streams = [read(path) for path in args.samples] if args.samples else None
    print(json.dumps(summarize(read(args.capture), streams), indent=2, allow_nan=False))
