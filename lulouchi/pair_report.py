"""Read a local pair_check stderr capture without opening either device."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(records, steps):
    def events(name):
        return [r for r in records if r.get("event") == name]

    def one(name):
        matches = events(name)
        if len(matches) != 1:
            raise ValueError(f"Expected one {name} event")
        return matches[0]

    cpu = one("cpu_verified")
    if cpu["shards"] != [5, 3] or cpu["rows"] != 8:
        raise ValueError("Unexpected CPU split")
    audits = events("python_audit")
    device = any(events(k) for k in ("baseline", "forward", "stress", "measured",
                                     "before_release", "after_release", "complete"))
    runs = 2 if device else 1
    if (sorted(r["role"] for r in audits) != ["controller"] + ["worker"] * runs
            or any(r["socket_attempts"] or r["blocked"] for r in audits)
            or any(r["ssh"] != (runs if r["role"] == "controller" else 0) for r in audits)):
        raise ValueError("Incomplete or unexpected Python network/process audit")
    result = dict(cpu_rows=cpu["rows"], python_audits=len(audits), ssh_sessions=runs)
    if runs == 1 and not steps:
        return result
    done = one("complete")
    warm, measured = events("stress"), events("measured")
    updates = warm + measured
    pairs = [(r["phase"], r["index"]) for r in events("forward")]
    if (pairs != [(r["event"], r["index"]) for r in updates]
            or [r["index"] for r in warm] != list(range(1, len(warm)+1))
            or done["measured_updates"] != len(measured) or len(measured) != steps
            or done["stress_updates"] != len(warm) or len(events("forward")) != len(updates)
            or [r["optimizer_step"] for r in updates] != list(range(1, len(updates)+1))
            or [r["index"] for r in measured] != list(range(1, steps+1))
            or any(r["sizes"] != [5, 3] or r["input_bytes"] != 12 or
                   len(r["timings"]["remote_backward_s"]) != 1 for r in updates)):
        raise ValueError("Incomplete updates, remote gradients or input accounting")
    starts = events("start")
    if any((r.get("build") or 0) >= 3 for r in starts):
        if (len(starts) != runs + 1 or len({r.get("build") for r in starts}) != 1
                or any(r.get("physical_calls") != [[5], [2, 1]] for r in updates)):
            raise ValueError("Missing rank microbatches or inconsistent builds")
        result.update(build=starts[0]["build"], physical_calls=[[5], [2, 1]])
    result.update(stress_updates=len(warm), measured_updates=steps, ranks=[])
    if measured:
        result["median_step_s"] = median(r["seconds"] for r in measured)
    before, after = one("before_release")["ranks"], one("after_release")["ranks"]
    samples = [one("baseline")["ranks"], *[r["ranks"] for r in events("forward") + updates], before, after]
    if any(len(rows) != 2 for rows in samples):
        raise ValueError("Missing rank")
    for i in range(2):
        rows = [pair[i] for pair in samples]
        if (len({r["physical_bytes"] for r in rows}) != 1
                or any(not 0 < r["physical_free_bytes"] <= r["physical_bytes"]
                       or r.get("memory_action", "stable") != "stable" for r in rows)):
            raise ValueError(f"Invalid memory sample on rank {i}")
        free = min(r["physical_free_bytes"]/r["physical_bytes"] for r in rows)
        if (free <= .20 or any(r["pressure"] != 1 or r["thermal"] != "nominal" for r in rows)
                or len({(r["swapins"], r["swapouts"]) for r in rows}) != 1):
            raise ValueError(f"Unsafe telemetry on rank {i}")
        keys = ("physical_free_bytes", "inactive_bytes", "speculative_bytes", "compressed_bytes",
                "process_bytes", "tensor_bytes", "driver_bytes")
        result["ranks"].append(dict(rank=i, samples=len(rows), min_free_fraction=free,
                                    peak_driver_bytes=max(r["driver_bytes"] for r in rows),
                                    before_after_bytes={k: [before[i][k], after[i][k]] for k in keys}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()
    with args.capture.open() as stream:
        records = [json.loads(line) for line in stream if line.lstrip().startswith("{")]
    print(json.dumps(summarize(records, args.steps), indent=2))


if __name__ == "__main__":
    main()
