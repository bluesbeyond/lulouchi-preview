"""Compare four completed prepared iNaturalist runs without exposing machine details."""

import argparse
import json
from pathlib import Path

from .inspect_run import fixed, fixed_rows, digest


def verify_epoch(rows, expected, batch):
    """Require the exact ordered sequence of complete updates and one possible tail."""
    if expected <= 0 or batch <= 0 or not rows or len(rows) != (expected + batch - 1) // batch:
        raise ValueError("Wrong epoch update count")
    for index, row in enumerate(rows):
        start = index * batch
        stop = min(expected, start + batch)
        if (row["step"], row["sample_start"], row["sample_stop"], row["loss_units"]) != (
                index + 1, start, stop, stop - start):
            raise ValueError(f"Wrong sample interval or denominator at step {index + 1}")
        if not row["ranks"] or any(r["count"] <= 0 for r in row["ranks"]):
            raise ValueError("Each active rank must process at least one sample")
        if row["shards"] != [r["count"] for r in row["ranks"]] or sum(row["shards"]) != stop - start:
            raise ValueError(f"Wrong shard counts at step {index + 1}")
        for rank, limit in zip(row["ranks"], row["micro"], strict=True):
            count = rank["count"]
            if (limit <= 0 or rank["physical_calls"] != [min(limit, count - i) for i in range(0, count, limit)]
                    or rank["sample_start"] != start or rank["sample_stop"] != start + count):
                raise ValueError(f"Invalid physical calls or rank positions at step {index + 1}")
            start += count



def measure(run, expected):
    plan = json.loads((run / "session.json").read_text())
    timing = json.loads((run / "timing.json").read_text())
    result = fixed(run)
    steps = [row for _, row in fixed_rows(run, "steps")]
    checkpoints = [row for _, row in fixed_rows(run, "checkpoints")]
    if (result["phase"] != "complete" or result["samples"] != expected or timing.get("exit_code") != 0
            or not checkpoints or checkpoints[-1]["cursor"] != expected
            or checkpoints[-1]["sha256"] != result["checkpoint_sha256"]):
        raise ValueError(f"{run.name} has no complete verified epoch")
    batch = sum(plan["plan"]["shards"])
    if (plan.get("precision", "fp32") != "fp32" or plan.get("audit_numerics", False)
            or plan.get("data_source", "node") != "node" or "elastic" in plan):
        raise ValueError("Use unaudited fixed FP32 runs with local image readers")
    if expected == 500_000 and (batch != 1280 or plan["seed"] != 197
            or plan["workload"].get("kwargs", {}).get("classes") != 10_000):
        raise ValueError("Use the 1,280-image, seed 197, 10,000-class reference job")
    verify_epoch(steps, expected, batch)
    latest = json.loads((run / "fit-checkpoints" / "checkpoints.json").read_text())["generations"][0]
    slot = run / "fit-checkpoints" / f"checkpoint-{latest['slot']}.pt"
    if (latest["step"], latest["cursor"], latest["sha256"]) != (
            len(steps), expected, result["checkpoint_sha256"]) or digest(slot) != latest["sha256"]:
        raise ValueError("Final checkpoint generation and sample ledger disagree")
    if timing.get("attempts") != 1:
        raise ValueError(f"{run.name} includes recovery. Compare it separately from uninterrupted epochs.")
    setup = fixed_rows(run, "setup")[0][1]
    if plan.get("require_native_mps") and any(m.get("mps_cpu_fallback") is not False for m in setup["members"]):
        raise ValueError("Missing native MPS evidence for one or more ranks")
    members = [entry["probe_fingerprint"] for entry in setup["members"]]
    if (any(len(row["ranks"]) != len(members) for row in steps)
            or any(m["samples"] != expected or m["model"] != setup["members"][0]["model"]
                   for m in setup["members"])):
        raise ValueError("Rank membership, model or sample count changed")
    contract = [plan[key] for key in ("manifest", "code_digest", "seed", "workload", "env_key")]
    contract.extend((plan["loader_workers"], setup["members"][0]["model"], sum(plan["plan"]["shards"])))
    wall = timing["process_s"]
    if not wall > 0 or not result["train_seconds"] > 0:
        raise ValueError("Invalid fit or training time")
    return contract, members, dict(samples=expected, updates=result["updates"],
                                   effective_batch=batch, tail=steps[-1]["loss_units"],
                                   train_seconds=result["train_seconds"],
                                   train_images_s=result["images_per_second"], elapsed_s=wall,
                                   epoch_images_s=expected / wall, last_loss=steps[-1]["loss"],
                                   checkpoint_sha256=result["checkpoint_sha256"])


def arguments(parser):
    for name in ("solo-a", "solo-b", "pair-a", "pair-b"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expect-samples", type=int, required=True)


def compare(args):
    runs = [measure(path, args.expect_samples) for path in (args.solo_a, args.solo_b, args.pair_a, args.pair_b)]
    if any(contract != runs[0][0] for contract, _, _ in runs):
        raise ValueError("Use the same data, initial model, loader settings, software and effective batch")
    (_, first, _), (_, second, _) = runs[:2]
    roles = [members for _, members, _ in runs]
    if len(first) != 1 or len(second) != 1 or first == second or roles[2:] != [first + second, second + first]:
        raise ValueError("Supply both solo runs and pair runs with the corresponding Macs as coordinator")
    totals = [result for _, _, result in runs]
    if len({row["updates"] for row in totals}) != 1:
        raise ValueError("The epoch comparisons must perform the same number of updates")
    solo_time = min(row["elapsed_s"] for row in totals[:2])
    solo_rate = max(row["train_images_s"] for row in totals[:2])
    for pair in totals[2:]:
        pair.update(elapsed_saved_pct=100 * (1 - pair["elapsed_s"] / solo_time),
                    training_throughput_gain_pct=100 * (pair["train_images_s"] / solo_rate - 1))
    print(json.dumps(dict(zip(("solo_a", "solo_b", "pair_a", "pair_b"), totals, strict=True)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
