"""Rank-local microbatch calibration and measured synchronous layout selection."""
import math
import statistics

from .rank_cost import bandwidth, cost_fields, costs, number

POLICY = "rank-service-v5"


def probe_strategy(settings, choices):
    """An explicit split table is a bounded search over paired physical layouts."""
    strategy = settings.get("strategy", "auto")
    if strategy not in ("auto", "layouts", "calibrate"):
        raise ValueError("probe.strategy must be auto, layouts or calibrate")
    if strategy != "auto":
        return strategy
    distinct = len({tuple(c["shards"]) for c in choices})
    if distinct > 1 and not settings.get("refinements", 0):
        return "layouts"
    return "calibrate"


def micro_sweep(shards, initial, limits, candidates):
    """Compare local service at identical shard boundaries, without a Cartesian sweep."""
    columns = []
    for i, (count, start, limit) in enumerate(zip(shards, initial, limits, strict=True)):
        ceiling = min(count, limit)
        if start < 1 or ceiling < 1:
            raise ValueError("Physical microbatch sizes must be positive")
        start = min(start, ceiling)
        provided = [min(ceiling, c["microbatches"][i]) for c in candidates]
        # Reach a one-call shard when the explicit per-rank limit allows it.
        # Walk upward in bounded increments, keeping the other ranks fixed.
        values = {start, *provided, max(1, (2 * start) // 3)}
        size = start
        while size < ceiling:
            size = min(ceiling, math.ceil(1.5 * size))
            values.add(size)
        columns.append(sorted(values))
    anchor = [min(values) for values in columns]
    sweep = [anchor]
    alternatives = [[m for m in values if m != anchor[i]] for i, values in enumerate(columns)]
    for j in range(max(map(len, alternatives))):
        for i, values in enumerate(alternatives):
            if j < len(values):
                candidate = anchor.copy()
                candidate[i] = values[j]
                sweep.append(candidate)
    return sweep


def quartiles(values):
    if not values:
        return None
    if len(values) == 1:
        return [values[0], values[0]]
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return [q1, q3]


def rank_profiles(windows):
    """Intervals must lie inside the timed window on the clock of the measured rank."""
    profiles = []
    for i in range(len(windows[0][0]["ranks"])):
        steps = [step["ranks"][i] for window in windows for step in window]
        totals = {field: sum(s[field] for s in steps) for field in
                  ("loader_wait_s", "mps_forward_s", "mps_backward_s")}
        totals["coordinator_read_s"] = sum(s.get("coordinator_read_s", 0.) for s in steps)
        service = sum(totals.values())
        count = sum(s["count"] for s in steps)
        if service <= 0 or count <= 0:
            raise ValueError("A measured rank needs positive service time and samples")
        rates, backgrounds, cpu = [], [], []
        coverage = dict(background=1., bytes=1., residency=1.)
        direct = any("bandwidth" in step for step in steps)
        counters = bandwidth(steps) if direct else {}
        traffic = duration = residence = resident_time = elapsed = 0.
        for window in windows:
            ranks = [step["ranks"][i] for step in window]
            rates.append(sum(s["count"] for s in ranks) /
                         sum(s.get(k, 0.) for s in ranks for k in totals))
            # A short window cannot borrow coverage from a longer one. Never
            # count overlapping intervals, even if the sample appears twice.
            start = ranks[0].get("probe_started", 0.)
            stop = ranks[-1].get("probe_finished", 0.)
            span = stop - start
            elapsed += span
            times = dict.fromkeys(coverage, 0.)
            values = []
            last = start
            for rank in ranks:
                for sample in rank.get("samples", []):
                    begin, end = sample.get("interval_start", 0.), sample.get("interval_end", 0.)
                    if not last <= begin < end <= stop:
                        continue
                    last = end
                    if number(sample.get("background_cpu_cores")):
                        values.append(sample["background_cpu_cores"])
                        times["background"] += end-begin
                    if not direct and number(sample.get("dram_bytes")):
                        traffic += sample["dram_bytes"]
                        duration += end-begin
                        times["bytes"] += end-begin
                    if not direct and number(sample.get("dram_high_residency")) and sample["dram_high_residency"] <= 1:
                        residence += sample["dram_high_residency"] * (end-begin)
                        resident_time += end-begin
                        times["residency"] += end-begin
            for key, seconds in times.items():
                coverage[key] = min(coverage[key], seconds / span if span > 0 else 0.)
            cpu.extend(values)
            backgrounds.append(quartiles(values) if span > 0 and times["background"] >= span*.8 else None)
        if direct:
            coverage.update(bytes=float("dram_bytes_per_image" in counters),
                            residency=float("dram_high_residency" in counters))
        elif coverage["bytes"] >= .8:
            counters.update(dram_bytes_per_image=traffic / duration * elapsed / count,
                            dram_bytes_s=traffic / duration)
        elif coverage["residency"] >= .8:
            counters.update(dram_high_residency=residence / resident_time)
        profiles.append(dict(**{k: v/len(steps) for k,v in totals.items()}, **costs(steps),
                             service_images_s=count/service, window_service_images_s=rates,
                             background_windows=backgrounds,
                             background_cpu_iqr=quartiles(cpu) if coverage["background"] >= .8 else None,
                             coverage=coverage, dram_bytes_per_image=counters.get("dram_bytes_per_image"),
                             dram_bytes_s=counters.get("dram_bytes_s"),
                             dram_high_residency=counters.get("dram_high_residency"),
                             peak_bytes=max(
                                 (r["physical_bytes"] - r["physical_free_bytes"]
                                  for s in steps for r in [s.get("memory", {}), *s.get("samples", [])]
                                  if "physical_bytes" in r and "physical_free_bytes" in r),
                                 default=None,
                             ),
                             mean_micro_calls=(statistics.mean(s["micro_calls"] for s in steps)
                                               if all("micro_calls" in s for s in steps) else None),
                             mean_loader_cpu_s=(statistics.mean(s["loader_cpu_s"] for s in steps)
                                                if all("loader_cpu_s" in s for s in steps) else None),
                             actual_micro_sizes=sorted({v for s in steps for v in s.get("actual_micro_sizes", [])})))
    return profiles


def overlaps(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def matching_background(a, b):
    left = a.get("background_windows", [a.get("background_cpu_iqr")])
    right = b.get("background_windows", [b.get("background_cpu_iqr")])
    return len(left) == len(right) and all(
        (x is None and y is None) or (x is not None and y is not None and overlaps(x, y))
        for x, y in zip(left, right)
    )


def choose_micros(trials, min_gain):
    """Choose one speed plateau per rank, then lower allocator and bandwidth cost."""
    chosen, decisions = [], []
    for i, seed in enumerate(trials[0]["rank_profiles"]):
        start = trials[0]["microbatches"][i]
        contenders = [(start, seed)]
        confounded, incomplete = [], []
        fastest = seed
        for trial in trials[1:]:
            profile, candidate = trial["rank_profiles"][i], trial["microbatches"][i]
            if candidate == start:
                continue
            if not matching_background(seed, profile) or not matching_background(fastest, profile):
                missing = any(x is None or y is None
                              for ref in (seed, fastest)
                              for x,y in zip(ref.get("background_windows", [ref.get("background_cpu_iqr")]),
                                             profile.get("background_windows", [profile.get("background_cpu_iqr")])))
                (incomplete if missing else confounded).append(candidate)
                continue
            contenders.append((candidate, profile))
            if all(x > (1+min_gain)*y for x,y in zip(profile["window_service_images_s"],
                                                      fastest["window_service_images_s"], strict=True)):
                fastest = profile
        # Compare every near tie to the same reference. Pairwise tie-breaking can
        # walk arbitrarily far down the throughput curve.
        near = [(m,p) for m,p in contenders if matching_background(fastest, p)
                and all(1/(1+min_gain) <= x/y <= 1+min_gain
                        for x,y in zip(p["window_service_images_s"], fastest["window_service_images_s"], strict=True))]
        metrics = cost_fields([p for _,p in near])
        micro, best = min(near, key=lambda pair: ([pair[1][k] for k in metrics], pair[0]))
        chosen.append(micro)
        decisions.append(dict(microbatch=micro, service_images_s=best["service_images_s"],
                              measured_sizes=sorted({size for size, _ in contenders}),
                              near_sizes=sorted({size for size, _ in near}),
                              compared_costs=metrics if len(near) > 1 else [],
                              selected_costs={k: best[k] for k in metrics},
                              background_confounded=confounded, background_incomplete=incomplete,
                              tie_bandwidth_metric=next((k for k in metrics if k.startswith("dram_")), None)
                              if len(near) > 1 else None,
                              background_observed=best["background_cpu_iqr"] is not None))
    return chosen, decisions


def allocator_violations(record):
    return [i for i, profile in enumerate(record.get("rank_profiles", []))
            if (used := profile.get("driver_fraction")) is not None and (not number(used) or used >= 1)]


def within_memory(record, ceiling):
    if allocator_violations(record):
        return False
    peaks = record.get("max_physical_used_fraction")
    if ceiling is None and peaks is None:
        return not record.get("probe_policy")
    limit = 1. if ceiling is None else ceiling
    return (isinstance(peaks, (tuple, list)) and len(peaks) == len(record["shards"])
            and all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= limit and p < .80 for p in peaks))


def check_selection(selection, ceiling):
    if selection not in ("balanced", "throughput", "memory_and_arrival"):
        raise ValueError("probe.selection must be balanced, throughput or memory_and_arrival")
    if selection == "memory_and_arrival" and ceiling is None:
        raise ValueError("memory_and_arrival requires training.physical_memory_target")


def choose_layout(trials, ceiling, min_gain, selection="balanced"):
    check_selection(selection, ceiling)
    safe = [r for r in trials if r.get("phase") != "micro" and within_memory(r, ceiling)
            and math.isfinite(r["images_s"]) and r["images_s"] > 0]
    if not safe:
        raise ValueError("No complete measured layout within the per-node memory ceiling")
    baseline = safe[0]
    if min_gain:
        threshold = baseline["observed_rate_range"][1]*(1+min_gain)
        challengers = [r for r in safe[1:] if r["observed_rate_range"][0] > threshold]
        if not challengers:
            return dict(baseline, selection_reason="retained_start")
        safe = challengers
    fastest = max(safe, key=lambda r:r["images_s"])
    if selection == "throughput":
        return dict(fastest, selection_reason="repeatable_gain" if min_gain else "measured_throughput")
    if selection == "memory_and_arrival":
        # Preserve the former five-point proximity preference on the safe side only.
        nearby = [r for r in safe if len(r.get("physical_used_fraction", ())) == len(r["shards"])
                  and all(ceiling-.05 <= value <= ceiling for value in r["physical_used_fraction"])]
        if not nearby:
            return dict(fastest, selection_reason="throughput_outside_target")
        best = min(nearby, key=lambda r: (r["arrival_gap_s"], r["root_wait_s"], -r["images_s"]))
        return dict(best, selection_reason="memory_and_arrival")
    # Resolve near ties (at most 1% throughput) using the idle time on BOTH ends.
    near = [r for r in safe if r["images_s"] >= fastest["images_s"]*.99]
    def cost(r):
        waits = r.get("rank_wait_s") or [r.get("arrival_gap_s", 0)]
        # Compute the spread within each update before averaging. Early
        # replies in one update must not cancel late replies in the next.
        return r.get("arrival_gap_s", max(waits)), max(waits), sum(waits), r["root_wait_s"], -r["images_s"]
    return dict(min(near, key=cost), selection_reason="throughput_and_rank_wait")
