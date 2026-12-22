"""Read a completed, trusted run. Export only numerical fields and fixed labels."""
import argparse
import csv
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean

from lulouchi.core.rank_cost import bandwidth, costs

from .compare_epochs import measure
from .inspect_run import fixed_rows, probe


def cleanup_summary(entries):
    """Consecutive in-job observations. Other allocations can overlap a trim."""
    events = []
    missing = streak = longest = driver = free = 0
    fields = ("physical_free_bytes", "driver_bytes", "tensor_bytes", "inactive_bytes",
              "speculative_bytes", "compressed_bytes", "pressure", "swapins", "swapouts")
    for step, rank in enumerate(entries, 1):
        for item in rank.get("mps_cleanup", []):
            event = {k: item[k] for k in ("physical_call", "reason", "elapsed_s", "collected_python") if k in item}
            event["step"] = step
            for point in ("before", "after"):
                event[point] = {k: item[point][k] for k in fields if k in item.get(point, {})}
            events.append(event)
            before, after = event["before"], event["after"]
            if any(type(row.get(key)) is not int for row in (before, after) for key in fields[:2]):
                missing += 1
                streak = 0
                continue
            drop = before["driver_bytes"] - after["driver_bytes"]
            change = after["physical_free_bytes"] - before["physical_free_bytes"]
            event.update(driver_drop_bytes=drop, free_change_bytes=change)
            driver += drop
            free += change
            streak = 0 if drop > 0 else streak + 1
            longest = max(longest, streak)
    known = len(events) - missing
    return dict(events=events, missing_pairs=missing, longest_no_driver_drop=longest if known else None,
                observed_driver_drop_bytes=driver if known else None,
                observed_free_change_bytes=free if known else None, net_benefit_bytes=None)


def rank_summary(entries):
    samples = [sample for entry in entries for sample in [entry["memory"], *entry["samples"]]]
    totals = {s["physical_bytes"] for s in samples}
    if len(totals) != 1 or len({s["boot_id"] for s in samples}) != 1:
        raise ValueError("Device or boot changed within the run")
    total = totals.pop()
    for s in samples:
        if not (0 < s["physical_free_bytes"] <= total and math.isclose(
                s["physical_free_bytes"] / total, s["physical_free_fraction"], abs_tol=1e-6)):
            raise ValueError("Inconsistent physical free telemetry")
    low = min(s["physical_free_bytes"] for s in samples)
    if low <= total / 5:
        raise ValueError("Physical free floor violated")
    result = dict(images=sum(r["count"] for r in entries),
                  calls=sum(len(r["physical_calls"]) for r in entries),
                  physical_bytes=total, minimum_free_bytes=low,
                  maximum_occupied_fraction=1 - low / total, **costs(entries))
    result["bandwidth"] = bandwidth(entries) or None
    missing = sum(not item.get("bandwidth") for item in entries)
    result["bandwidth_missing_steps"] = missing
    result["bandwidth_status"] = ("missing_intervals" if missing else
                                  "invalid_or_mixed_counters" if result["bandwidth"] is None else
                                  "dram_bytes" if "dram_bytes_s" in result["bandwidth"] else "residency_only")
    cleanups = [c for r in entries for c in r.get("mps_cleanup", [])]
    result["mps_cleanup_counts"] = dict(Counter(c["reason"] for c in cleanups))
    result["cleanup_observations"] = cleanup_summary(entries)
    result["mps_cleanup_seconds"] = sum(c["elapsed_s"] for c in cleanups)
    for field in ("inactive", "speculative", "compressed", "process", "file_backed", "wired"):
        result[f"peak_{field}_bytes"] = max(s[field + "_bytes"] for s in samples)
    result["pressure_levels"] = sorted({s["pressure"] for s in samples})
    for counter in ("Swapins", "Swapouts"):
        values = [s["vm_pages"][counter] for s in samples]
        result[counter.lower() + "_range"] = max(values) - min(values)
    for field in ("loader_wait_s", "mps_forward_s", "mps_backward_s", "gradient_ready_s",
                  "gradient_delivery_s", "wait_after_delivery_s", "weight_send_s",
                  "gradient_return_s", "request_bytes", "response_bytes"):
        values = [entry[field] for entry in entries if field in entry]
        result["total_" + field] = sum(values) if len(values) == len(entries) else None
    return result


def thermal_levels(run, ranks):
    levels = [Counter() for _ in range(ranks)]
    path = run / "resources.sqlite3"
    if not path.exists():
        return [None] * ranks
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for record, in db.execute("SELECT payload FROM records WHERE stream='resources'"):
            nodes = json.loads(record)["nodes"]
            if len(nodes) != ranks:
                continue
            for counts, node in zip(levels, nodes, strict=True):
                state = node.get("thermal_pressure")
                if node.get("online") and state in ("nominal", "fair", "serious", "critical"):
                    counts[state] += 1
    return [dict(c) or None for c in levels]


def meter(row):
    result = {key: row[key] for key in ("step", "sample_start", "sample_stop", "loss_units",
                                          "loss", "train_s", "step_s", "sync_wait_s",
                                          "delivery_spread_s", "gradient_merge_s")}
    for i, (rank, width) in enumerate(zip(row["ranks"], row["micro"], strict=True)):
        if rank["reader"] != "self":
            raise ValueError("Expected local image readers")
        result.update({f"r{i}_{k}": rank[k] for k in (
            "sample_start", "sample_stop", "count", "mps_forward_s", "mps_backward_s",
            "loader_wait_s", "gradient_ready_s", "gradient_delivery_s")})
        result[f"r{i}_micro"] = width
        result[f"r{i}_calls"] = "+".join(map(str, rank["physical_calls"]))
        result[f"r{i}_free_min"] = min(s["physical_free_fraction"]
                                      for s in [rank["memory"], *rank["samples"]])
    return result


def summarize(run, qualification, expected):
    _, members, summary = measure(run, expected)
    session = json.loads((run / "session.json").read_text())
    selected = json.loads((qualification / "selection.json").read_text())
    report = probe(qualification)
    if (report["partial"] or any(report[key] != session[key] for key in
                                 ("manifest", "code_digest", "env_key", "seed")) or
            any(session["plan"].get(k) != v for k, v in selected.items())):
        raise ValueError("Use the complete probe that qualified this fit")
    steps = [s for _, s in fixed_rows(run, "steps")]
    if (steps[0]["shards"], steps[0]["micro"]) != (selected["shards"], selected["microbatches"]):
        raise ValueError("First update and selected layout disagree")
    ranks = len(members)
    summary["probe"] = {k: report[k] for k in ("trials", "rejections", "rejection_details", "margins", "selection_reason")}
    summary["checkpoint_steps"] = [r["step"] for _, r in fixed_rows(run, "checkpoints")]
    summary["checkpoint_triggers"] = []
    for index in summary["checkpoint_steps"]:
        reasons = []
        if not index:
            reasons.append("initial")
        else:
            row = steps[index-1]
            if index % session.get("checkpoint_steps", 25) == 0:
                reasons.append("periodic")
            if row["sample_start"] // 50000 != row["sample_stop"] // 50000:
                reasons.append("crossed_50000")
            if row["sample_stop"] == expected:
                reasons.append("final")
        summary["checkpoint_triggers"].append(dict(step=index, reasons=reasons or ["other"]))
    from .inspect_run import balance_events
    summary["balance"] = balance_events(run)
    summary["wait_fraction"] = sum(s["sync_wait_s"] for s in steps) / summary["train_seconds"]
    for field in ("sync_wait_s", "delivery_spread_s", "gradient_merge_s"):
        summary["mean_" + field] = mean(step[field] for step in steps)
    summary["ranks"] = [rank_summary([row["ranks"][i] for row in steps]) for i in range(ranks)]
    for rank, levels in zip(summary["ranks"], thermal_levels(run, ranks), strict=True):
        rank["thermal_samples"] = levels
    return summary, [meter(row) for row in steps]


def arguments(parser):
    parser.add_argument("run", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    parser.add_argument("--expect-samples", type=int, default=500_000)


def export(args):
    stats, rows = summarize(args.run, args.probe, args.expect_samples)
    data = json.dumps(stats, allow_nan=False, indent=2)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(data + "\n", encoding="utf-8")
    with (args.output / "steps.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {stats['updates']} updates and {stats['samples']} samples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    export(parser.parse_args())


if __name__ == "__main__":
    main()
