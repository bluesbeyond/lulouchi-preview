"""Dataset-local training and measurement using the same native gradient exchange."""

from contextlib import closing
from pathlib import Path
import signal
import statistics
import sys
import time

import torch

from ..awake import prevent_idle_sleep
from ..fixed_training import ActiveGroup, ProbeCeilingExceeded, ResourceGuardError
from ..monitoring.metrics_log import MetricsLog
from ..job_files import load, save
from .probe_policy import POLICY, choose_layout, choose_micros, micro_sweep, rank_profiles, within_memory
from .probe_policy import matching_background, probe_strategy, check_selection
from .rank_cost import device_peaks
from .plan import refine, retune, sections, vector
from ..resource_probe import thermal_pressure


class ProbeCapacityError(ValueError):
    """A probe ran out of eligible layouts under the physical or driver ceiling."""


class ProbeBudgetExpired(Exception):
    """Separate the probe budget from network timeouts and optional OSError handlers."""


def _check_deadline(deadline):
    # Signals can be deferred by a native call or absorbed by an optional reader.
    # Never admit a window if it returned after its monotonic deadline.
    if deadline is not None and time.monotonic() >= deadline:
        raise ProbeBudgetExpired("Dataset probe reached its wall-time budget")


def _check_metal(detect):
    if failed := detect():
        raise RuntimeError(f"Metal command buffer failure in {failed}")


def update(group, opt, detect):
    begin = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    row = group.backward()
    group.local.coordinator_memory("after_gradient_merge", row["ranks"][0])
    opt.step()
    torch.mps.synchronize()
    if "numerics" in row:
        from ..fixed_training import input_digest

        # The digest covers named buffers and optimizer slots after this update.
        row["numerics"].update(model_sha256=input_digest(group.local.model.state_dict()),
                               optimizer_sha256=input_digest(opt.state_dict()))
    group.local.coordinator_memory("after_optimizer_before_publication", row["ranks"][0])
    _check_metal(detect)
    row.update(
        step_s=time.perf_counter() - begin, at=time.time(), shards=list(group.shards), micro=group.micro
    )
    return row


def select_probe_plan(trials, min_gain):
    if not min_gain:
        return max(trials, key=lambda row: row["images_s"])
    baseline, *alternatives = trials
    threshold = baseline["observed_rate_range"][1] * (1 + min_gain)
    eligible = [row for row in alternatives if row["observed_rate_range"][0] > threshold]
    return max(eligible, key=lambda row: row["images_s"], default=baseline)


def select_workload_plan(trials, cfg):
    return choose_layout(trials, cfg.get("physical_memory_target"), cfg["probe"].get("min_gain", 0),
                         cfg["probe"].get("selection", "balanced"))


def probe_memory(rows, ranks):
    """Return the per-rank mean and maximum of the timed physical peaks."""
    averages, maximums = [], []
    for rank in range(ranks):
        peaks = []
        for row in rows:
            reading = row["ranks"][rank]
            samples = [reading.get("memory", {}), *reading.get("samples", [])]
            fractions = [sample.get("physical_free_fraction") for sample in samples]
            if any(type(f) not in (int, float) or not 0 <= f <= 1 for f in fractions):
                return None
            peaks.append(1 - min(fractions))
        averages.append(statistics.mean(peaks))
        maximums.append(max(peaks))
    return averages, maximums


def _progress(store, stage, **values):
    remaining = signal.getitimer(signal.ITIMER_REAL)[0]
    data = dict(stage=stage, **values)
    if remaining:
        data["remaining_s"] = round(remaining, 1)
    if data.get("completed_steps") and "pending_steps" in data and data.get("elapsed_s"):
        estimate = data["elapsed_s"] * data["pending_steps"] / data["completed_steps"]
        data.update(eta_s=round(estimate, 1), budget_at_risk=bool(remaining and estimate >= .90*remaining))
        if data["budget_at_risk"]:
            data["advice"] = "Keep this run. If incomplete, increase probe.seconds (max 600) in a fresh run."
    store.append("probe-progress", data)
    print("[probe]", " ".join(f"{key}={value}" for key, value in data.items()), file=sys.stderr, flush=True)


def probe(group, cfg, store, detect, *, deadline=None):
    _check_deadline(deadline)
    settings = cfg["probe"]
    sizes = cfg["initial_shards"]
    micros = cfg["initial_micro"]
    n = len(sizes)
    required = cfg.get("require_shard_probe", False)
    choices = [dict(shards=sizes, microbatches=micros), *settings.get("candidates", [])]
    auto = len(choices) == 1
    staged = cfg.get("probe_policy") == POLICY or auto
    refinements = settings.get("refinements", 0)
    samples = group.members[0]["samples"]
    repeat = required and "sample_offsets" not in settings and samples >= 8 * sum(sizes)
    windows = settings.get("windows", 2 if repeat else 1)
    min_gain = settings.get("min_gain", 0)
    offsets = settings.get("sample_offsets", [0, samples // 2] if repeat and windows == 2 else None)
    if type(refinements) is not int or not 0 <= refinements <= 8:
        raise ValueError("Probe refinements must be an integer between 0 and 8")
    if type(windows) is not int or not 1 <= windows <= 3:
        raise ValueError("Probe windows must be an integer between 1 and 3")
    if type(min_gain) not in (int, float) or not 0 <= min_gain < 1:
        raise ValueError("Probe min_gain must be in [0, 1)")
    if offsets is not None and (not isinstance(offsets, list) or len(offsets) != windows
                                or any(type(offset) is not int or offset < 0 for offset in offsets)):
        raise ValueError("Probe sample_offsets requires a nonnegative offset per window")
    starts = offsets if offsets is not None else [0] * windows
    for c in choices:
        vector(c["shards"], n, "probe shards")
        vector(c["microbatches"], n, "probe microbatches")
        if any(m > cap for m, cap in zip(c["microbatches"], (cfg["micro_limits"][k] for k in cfg.get("names", cfg["micro_limits"])), strict=True)):
            raise ValueError("Candidate exceeds a configured microbatch limit")
        span = 4 * sum(c["shards"])
        if max(starts) + span > samples:
            raise ValueError("The current dataset must cover four complete probe batches")
        if offsets is not None and any(right - left < span for left, right in zip(starts, starts[1:])):
            raise ValueError("Probe sample_offsets must select ordered, disjoint sample windows")
        if (staged or required or refinements or min_gain) and sum(c["shards"]) != sum(sizes):
            raise ValueError("Shard comparisons require the same effective batch for every candidate")
    check_selection(settings.get("selection", "balanced"), cfg.get("physical_memory_target"))
    strategy = probe_strategy(settings, choices) if staged else "legacy"
    if strategy == "layouts" and required and n > 1 and sum(sizes) > n and all(
            c["shards"] == sizes for c in choices):
        raise ValueError("Provide at least two distinct splits for probe.strategy=layouts")
    if not staged and required and n > 1 and sum(sizes) > n and all(c["shards"] == sizes for c in choices):
        donor = max(range(n), key=sizes.__getitem__)
        receiver = min((i for i in range(n) if i != donor), key=sizes.__getitem__)
        alternative = list(sizes)
        moved = max(1, sizes[donor] // 16)
        alternative[donor] -= moved
        alternative[receiver] += moved
        choices.append(dict(shards=alternative,
                            microbatches=[min(m, s) for m, s in zip(micros, alternative)],
                            origin="estimated"))
    initial = {k: v.detach().to("cpu", copy=True) for k, v in group.local.model.state_dict().items()}
    completed_steps = 0
    started = time.monotonic()
    # Count the known queue only. Adaptive refinements do not exist yet.
    pending_layouts = 0

    def run_window(candidate, number, window, phase):
        nonlocal completed_steps
        _check_deadline(deadline)
        shards, micro = candidate["shards"], candidate["microbatches"]
        offset = starts[window]
        context = dict(trial=number, window=window+1, windows=windows, shards=shards,
                       microbatches=micro, strategy=strategy)
        pending = 4 * (windows - window + pending_layouts * windows) if strategy == "layouts" else 4
        if strategy == "layouts":
            context["max_refinements"] = refinements
        context["eta_scope"] = "queued_layouts" if strategy == "layouts" else "current_window"
        _progress(store, phase, **context, step=0, completed_steps=completed_steps, pending_steps=pending,
                  elapsed_s=round(time.monotonic()-started, 1))
        receipts = group.clear_trial_cache(cfg.get("seed", 197))
        store.append("mps-cleanup", dict(reason="probe_window", trial=number, window=window+1, ranks=receipts))
        group.local.model.load_state_dict(initial)
        opt = group.local.spec.optimizer(group.local.params)
        group.configure(shards, micro, 4 * sum(shards), offset=offset)
        rows = []
        for step in range(4):
            _check_deadline(deadline)
            try:
                row = update(group, opt, detect)
                _check_deadline(deadline)
            except ProbeCeilingExceeded as exc:
                for item in exc.evidence:
                    item.update(step=step+1, window=window+1)
                    if len(exc.ranks) == 1:
                        item.setdefault("rank", exc.ranks[0])
                # The normal post-update Metal check was skipped on this path.
                _check_metal(detect)
                raise
            over_budget, evidence = [], []
            for rank, (item, assigned, limit) in enumerate(zip(row["ranks"], shards, micro, strict=True)):
                calls = item.get("physical_calls")
                expected = [min(limit, assigned - start) for start in range(0, assigned, limit)]
                if (staged or calls is not None) and (calls != expected or item["count"] != assigned):
                    raise RuntimeError(f"Rank {rank} did not execute the proposed physical layout")
                memory = item.get("memory", {})
                budget = memory.get("allocator_budget_bytes")
                if budget is not None or cfg.get("probe_policy") == POLICY:
                    driver, _ = device_peaks(item)
                    if type(budget) is not int or budget <= 0 or type(driver) is not int:
                        raise RuntimeError(f"Incomplete MPS budget on rank {rank}")
                    if driver >= budget:
                        over_budget.append(rank)
                    evidence.append(dict(kind="driver_ceiling", rank=rank, stage="update",
                                         at=time.time(), observed_bytes=driver, limit_bytes=budget,
                                         step=step+1, window=window+1, over_bytes=driver-budget))
            if over_budget:
                raise ProbeCeilingExceeded(f"Ranks {over_budget} reached their MPS budget", ranks=over_budget, evidence=evidence)
            store.append("probe-step", dict(row, warmup=step==0, trial=number, window=window+1,
                                            sample_offset=offset))
            rows.append(row)
            completed_steps += 1
            _progress(store, phase, **context, step=step+1, completed_steps=completed_steps,
                      pending_steps=pending-step-1,
                      elapsed_s=round(time.monotonic()-started, 1), step_s=round(row["step_s"], 3),
                      images_s=round(sum(shards)/row["step_s"], 2),
                      wait_s=round(row["sync_wait_s"], 3), warmup=step == 0)
        return rows

    def summarize(candidate, blocks, phase, number):
        _check_deadline(deadline)
        shards, micro = candidate["shards"], candidate["microbatches"]
        windows = [block[1:] for block in blocks]
        rr = [row for window in windows for row in window]
        all_rows = [row for block in blocks for row in block]
        repeats = [3*sum(shards)/sum(r["step_s"] for r in window) for window in windows]
        rate = len(rr)*sum(shards)/sum(r["step_s"] for r in rr)
        record = dict(
            shards=shards,
            microbatches=micro,
            images_s=rate,
            replicates=len(rr),
            root_wait_s=statistics.mean(r["sync_wait_s"] for r in rr),
            arrival_s=[
                statistics.mean(r["ranks"][i]["gradient_delivery_s"] for r in rr) for i in range(n)
            ],
            peak_bytes=[max(r["ranks"][i]["system_peak_bytes"] for r in rr) for i in range(n)],
        )
        arrivals = [[rank["gradient_delivery_s"] for rank in row["ranks"]] for row in rr]
        record["arrival_gap_s"] = statistics.mean(max(rank) - min(rank) for rank in arrivals)
        ready = [[rank.get("gradient_ready_s", rank["gradient_delivery_s"]) for rank in row["ranks"]]
                 for row in rr]
        # The ready message precedes the gradient payload. Use completed
        # receipts on the controller's clock for placement, in either direction.
        record["ready_wait_s"] = [statistics.mean(max(t)-t[i] for t in ready) for i in range(n)]
        record["rank_wait_s"] = [statistics.mean(max(t)-t[i] for t in arrivals) for i in range(n)]
        record["delivery_offset_s"] = [statistics.mean(t[i]-t[0] for t in arrivals) for i in range(n)]
        if phase:
            record.update(trial=number, phase=phase, origin=candidate.get("origin", phase), probe_policy=POLICY,
                          rank_profiles=rank_profiles(windows))
        if memory := probe_memory(all_rows, n):
            record["physical_used_fraction"], record["max_physical_used_fraction"] = memory
        if refinements and not phase:
            record["origin"] = candidate.get("origin", "seed")
        record.update(window_images_s=repeats, observed_rate_range=[min(repeats), max(repeats)])
        return record, rr

    def measure(candidate, number, phase=None):
        blocks = [run_window(candidate, number, w, phase or "shard") for w in range(len(starts))]
        return summarize(candidate, blocks, phase, number)

    if strategy == "layouts":
        # Keep each shard/micro pair intact. Finish both windows of one
        # candidate before starting another so only full layouts can qualify.
        unique = {}
        for candidate in choices:
            key = tuple(candidate["shards"]), tuple(candidate["microbatches"])
            unique.setdefault(key, candidate)
        _progress(store, "plan", strategy=strategy, layouts=len(unique), windows=windows,
                  planned_steps=4*windows*len(unique), max_refinements=refinements)
        measured, captures = [], {}
        queue = list(unique.values())
        seen = set(unique)
        for index in range(len(queue) + refinements):
            if index == len(queue):
                if not measured:
                    break
                best = select_workload_plan(measured, cfg)
                proposal = refine(captures[best["trial"]], best, seen)
                if not proposal:
                    break
                seen.add((tuple(proposal["shards"]), tuple(proposal["microbatches"])))
                queue.append(proposal)
            pending_layouts = len(queue) - index - 1
            candidate, number = queue[index], index + 1
            try:
                record, rows = measure(candidate, number, "shard")
            except ProbeCeilingExceeded as exc:
                store.append("probe-rejection", dict(shards=candidate["shards"],
                             microbatches=candidate["microbatches"], trial=number,
                             phase="shard", ranks=list(exc.ranks), evidence=list(exc.evidence), reason=str(exc)))
                _progress(store, "rejected", trial=number, ranks=list(exc.ranks),
                          completed_steps=completed_steps, pending_steps=pending_layouts*windows*4,
                          elapsed_s=round(time.monotonic()-started, 1), eta_scope="queued_layouts")
                continue
            record.update(strategy=strategy,
                          origin="configured_layout" if index < len(unique) else "refinement")
            captures[number] = rows
            if not within_memory(record, cfg.get("physical_memory_target")):
                store.append("probe-rejection", dict(record, reason="incomplete_or_unsafe_memory"))
                _progress(store, "rejected", trial=number, completed_steps=completed_steps)
                continue
            store.append("trials", record)
            measured.append(record)
        if not measured:
            raise ProbeCapacityError("No complete measured layout within the per-node memory ceiling")
        return select_workload_plan(measured, cfg)

    if staged:
        limits = [cfg["micro_limits"][name] for name in cfg.get("names", cfg["micro_limits"])]
        sweep = micro_sweep(sizes, micros, limits, choices[1:])
        candidates = [dict(shards=sizes, microbatches=m) for m in sweep]
        _progress(store, "plan", strategy=strategy, micro_trials=len(candidates), windows=windows,
                  calibration_steps=4*windows*len(candidates))
        blocks = [[] for _ in candidates]
        rejected = set()
        blocked = {}
        store.append("probe-search", dict(limits=limits, reference=sweep[0], candidates=sweep))
        for window in range(len(starts)):
            order = range(len(candidates))
            for index in (reversed(order) if window % 2 else order):
                if index in rejected:
                    continue
                changed = [i for i, size in enumerate(sweep[index]) if size != sweep[0][i]]
                if any(i in blocked and sweep[index][i] >= blocked[i] for i in changed):
                    rejected.add(index)
                    store.append("probe-rejection", dict(**candidates[index], trial=index+1,
                                 window=window+1, phase="micro", reason="previous_ceiling"))
                    continue
                try:
                    block = run_window(candidates[index], index+1, window, "micro")
                    memory = probe_memory(block, n)
                    if memory is None:
                        raise RuntimeError("Incomplete physical memory data during calibration")
                    if not within_memory(dict(shards=sizes, max_physical_used_fraction=memory[1]),
                                         cfg.get("physical_memory_target")):
                        limit = cfg.get("physical_memory_target") or .80
                        ranks = tuple(i for i, peak in enumerate(memory[1]) if peak > limit or peak >= .80)
                        raise ProbeCeilingExceeded("Calibration peak exceeded the per-rank ceiling", ranks=ranks)
                    blocks[index].append(block)
                except ProbeCeilingExceeded as exc:
                    rejected.add(index)
                    for i in exc.ranks or changed:
                        if i in changed:
                            blocked[i] = min(blocked.get(i, limits[i]), sweep[index][i])
                    store.append("probe-rejection", dict(**candidates[index], trial=index+1,
                                 window=window+1, phase="micro", ranks=list(exc.ranks), evidence=list(exc.evidence), reason=str(exc)))
                    # Every unchanged rank is still at its reference size.
                    if index == 0 or any(i not in changed for i in exc.ranks):
                        raise ProbeCapacityError("Common microbatch reference exceeded the memory ceiling") from exc
        # In reverse order a larger candidate may already have finished when a
        # smaller size fails. Its earlier success cannot override the new ceiling.
        for index, vector_sizes in enumerate(sweep):
            if index not in rejected and any(vector_sizes[i] >= cap for i, cap in blocked.items()):
                rejected.add(index)
                store.append("probe-rejection", dict(**candidates[index], trial=index+1,
                             phase="micro", reason="superseded_by_lower_ceiling"))
        calibrated = [summarize(candidate, blocks[i], "micro", i+1)
                      for i,candidate in enumerate(candidates) if i not in rejected]
        return staged_probe(cfg, choices, calibrated, len(candidates), measure, store)
    seen = set()
    position = 0
    remaining = refinements
    best = None
    best_rows = None
    measured = []
    while position < len(choices) or remaining:
        if position == len(choices):
            proposal = refine(best_rows, best, seen)
            if proposal is None:
                break
            choices.append(proposal)
            remaining -= 1
        candidate = choices[position]
        position += 1
        shards, micro = candidate["shards"], candidate["microbatches"]
        key = tuple(shards), tuple(micro)
        if key in seen:
            continue
        seen.add(key)
        record, rr = measure(candidate, len(seen))
        store.append("trials", record)
        measured.append(record)
        if best is None or record["images_s"] > best["images_s"]:
            best, best_rows = record, rr
    selected = select_workload_plan(measured, cfg)
    if min_gain:
        store.append("probe-verdict", dict(min_gain=min_gain, measured_candidates=len(measured),
                                         kept_baseline=selected["selection_reason"] == "retained_start",
                                         shards=selected["shards"]))
    return selected


def staged_probe(cfg, choices, calibrated, micro_trials_count, measure, store):
    sizes = cfg["initial_shards"]
    settings = cfg["probe"]
    ceiling = cfg.get("physical_memory_target")
    micro_trials, measured = [], []
    saved_windows = {}
    for record, steps in calibrated:
        store.append("micro-trials", record)
        if within_memory(record, ceiling):
            micro_trials.append(record)
            saved_windows[tuple(record["microbatches"])] = (record, steps)
        elif record["trial"] == 1:
            raise ProbeCapacityError("Common microbatch reference lacks a safe peak on every node")
    if not micro_trials or micro_trials[0]["trial"] != 1:
        raise ValueError("Missing common microbatch reference")
    micros, decisions = choose_micros(micro_trials, settings.get("min_gain", .01))

    splits = [sizes, *(c["shards"] for c in choices[1:])]
    seen = set()
    captures = {}
    def test(split, *, fresh=False):
        micro = [min(s,m) for s,m in zip(split,micros,strict=True)]
        key = tuple(split), tuple(micro)
        if key in seen:
            store.append("probe-rejection", dict(shards=split, microbatches=micro, phase="shard",
                                                 reason="repeated_layout"))
            return
        seen.add(key)
        candidate = dict(shards=split, microbatches=micro)
        if not fresh and split == sizes and tuple(micro) in saved_windows:
            earlier, steps = saved_windows[tuple(micro)]
            record = dict(earlier, phase="shard", origin="measured_reference")
        else:
            number = micro_trials_count + len(seen)
            try:
                record, steps = measure(candidate, number, "shard")
            except ProbeCeilingExceeded as exc:
                store.append("probe-rejection", dict(**candidate, trial=number, phase="shard",
                                                     ranks=list(exc.ranks), evidence=list(exc.evidence), reason=str(exc)))
                return exc.ranks
        record["micro_selection"] = decisions
        store.append("trials", record)
        if within_memory(record, ceiling):
            measured.append(record)
            captures[tuple(split)] = steps

    failed = test(sizes)
    reduced = set()
    reference, initial = choose_micros(micro_trials[:1], settings.get("min_gain", .01))
    while not measured and failed:
        # Only replace the ranks which actually crossed their ceiling. Recheck
        # this combination with fresh windows, even when the vector looks familiar.
        if any(i in reduced or micros[i] == reference[i] for i in failed):
            raise ValueError("A rank exceeded the ceiling at its reference microbatch")
        for i in failed:
            micros[i], decisions[i] = reference[i], initial[i]
            reduced.add(i)
        failed = test(sizes, fresh=True)
    fallback = not measured
    if fallback:
        # An anonymous limit invalidates the old evidence on every rank.
        micros, decisions = reference, initial
        test(sizes, fresh=True)
    if not measured:
        raise ProbeCapacityError("Initial measured layout exceeded the memory ceiling")
    # Independently fast replicas can finish far apart. Reuse completed
    # synchronous windows at these same shard boundaries before moving rows.
    # After a ceiling rejection only the freshly rechecked layout can seed fit.
    reference = measured[0]
    if not reduced and not fallback and len(sizes) > 1 and "arrival_gap_s" in reference:
        comparisons = [reference]
        for option in micro_trials:
            caps = option["microbatches"]
            if (caps == micros or option["shards"] != sizes or "arrival_gap_s" not in option
                    or any(m not in d["measured_sizes"] for m,d in zip(caps, decisions, strict=True))
                    or not all(matching_background(a, b) for a,b in zip(
                        reference["rank_profiles"], option["rank_profiles"], strict=True))):
                continue
            comparisons.append(dict(option, phase="shard", origin="measured_reference"))
        preferred = select_workload_plan(comparisons, cfg)
        if preferred["microbatches"] != micros:
            micros = preferred["microbatches"]
            test(sizes)
            reference = measured[-1]
    store.append("micro-selection", dict(microbatches=micros, ranks=decisions, probe_policy=POLICY,
                                         reduced_ranks=sorted(reduced), fallback_to_reference=fallback))
    if len(sizes) > 1 and sum(sizes) > len(sizes):
        # Use actual per-rank arrivals and service costs to nominate the first challenger.
        proposed = refine(captures[tuple(sizes)], reference, seen)
        if proposed:
            splits.insert(1, proposed["shards"])
    for split in splits[1:]:
        test(split)
    for _ in range(settings.get("refinements", 0)):
        best = select_workload_plan(measured, cfg)
        proposal = refine(captures[tuple(best["shards"])], best, seen)
        if not proposal:break
        test(proposal["shards"])
    return select_workload_plan(measured, cfg)


def fit(group, cfg, store, folder, detect, *, resume=False):
    from .balance import Balance
    from .fixed_resume import FitCheckpoints

    probe_plan = cfg["plan"]
    active = dict(probe_plan)
    opt = group.local.spec.optimizer(group.local.params)
    total = group.members[0]["samples"]
    step = cursor = loss_units = 0
    loss_sum = 0.0
    prior_time = elapsed = last_milestone = 0.0
    checkpoints = FitCheckpoints(folder, cfg, group, opt, store)
    if resume:
        saved = checkpoints.restore()
        step, cursor, active = saved["step"], saved["cursor"], saved["plan"]
        loss_sum, loss_units = saved["loss_sum"], saved["loss_units"]
        prior_time = elapsed = saved["train_s"]
        last_milestone = saved["last_milestone"]

    def save_checkpoint():
        stable = active
        if balance and balance.trial:
            stable = dict(probe_plan, shards=balance.trial["shards"], microbatches=balance.trial["microbatches"])
        checkpoints.commit(dict(step=step, cursor=cursor, loss_sum=loss_sum, loss_units=loss_units,
                                train_s=elapsed, last_milestone=last_milestone), stable)
        print(f"[fit] checkpoint step={step} durable={cursor}/{total}", file=sys.stderr, flush=True)

    policy = cfg.get("dynamic_balance")
    balance = None
    if policy:
        # Reconstruct upper bounds from the current qualified probe. Resume
        # from the durable layout, without inheriting a trial or old observations.
        choices = probe_plan.get("micro_selection", []) if probe_plan.get("probe_policy") == POLICY else []
        bounds = list(probe_plan["microbatches"])
        if choices and not probe_plan.get("shard_probe", {}).get("timed_out"):
            for i, decision in enumerate(choices):
                limit = cfg["micro_limits"][cfg["names"][i]]
                bounds[i] = min(limit, max([bounds[i], *decision.get("measured_sizes", [])]))
        balance = Balance(policy, cfg.get("physical_memory_target", .60), active["shards"],
                          active["microbatches"], qualified=bounds)
    if not resume:
        save_checkpoint()
    count = 0
    begin = time.monotonic()
    while cursor < total:
        if count == 0:
            shards, count = next(sections(total - cursor, active["shards"]))
            micros = [min(m, s) for m, s in zip(active["microbatches"], shards, strict=True)]
            group.configure(shards, micros, count * sum(shards), offset=cursor)
        row = update(group, opt, detect)
        start = cursor
        step += 1
        cursor += sum(shards)
        count -= 1
        units = row.get("loss_units", sum(shards))
        loss_units += units
        loss_sum += row["loss"] * units
        elapsed = prior_time + time.monotonic() - begin
        row.update(step=step, images=cursor, sample_start=start, sample_stop=cursor,
                   train_s=elapsed, images_s=cursor / elapsed, train_loss=loss_sum / loss_units)
        store.append("steps", row)
        if step == 1 or step % 5 == 0 or cursor == total:
            print(f"[fit] step={step} processed={cursor}/{total} images_s={row['images_s']:.2f} "
                  f"shards={shards} microbatches={micros} "
                  f"calls={[rank.get('physical_calls') for rank in row.get('ranks', [])]} "
                  f"wait_s={row.get('sync_wait_s')} full_gap_s={row.get('delivery_spread_s')}",
                  file=sys.stderr, flush=True)
        if balance and shards == active["shards"]:
            for event in balance.observe(row, allow_change=total - cursor >= sum(shards)):
                store.append("balance", dict(event, after_step=step, next_sample=cursor))
                from .balance import decision_text
                print(f"[fit] step={step} {decision_text(event)}", file=sys.stderr, flush=True)
            if (balance.shards, balance.micros) != (active["shards"], active["microbatches"]):
                active = dict(probe_plan, shards=balance.shards, microbatches=balance.micros)
                count = 0
        milestone = cursor == total or cursor // 50_000 != start // 50_000
        if milestone:
            store.append("milestones", dict(step=step, images=cursor, train_s=elapsed,
                                           segment_s=elapsed - last_milestone, train_loss=loss_sum / loss_units))
            last_milestone = elapsed
        if milestone or step % cfg.get("checkpoint_steps", 25) == 0:
            save_checkpoint()
    return dict(
        images=cursor,
        steps=step,
        train_loss=loss_sum / loss_units,
        train_s=elapsed,
        images_s=cursor / elapsed,
    )


def run(action, folder, *, resume=False, purge=None):
    from ..monitoring.run_resources import recording
    from ..pool_config import read_config

    cfg = load(folder / "session.json")
    if purge is not None:
        cfg["purge_override"] = purge
    nodes = cfg["peers"]
    if "elastic" in cfg:
        nodes = read_config(cfg["elastic"]["pool"], all_workers=True)["cluster"]["workers"]
    from contextlib import nullcontext
    from .fixed_resume import fit_lock

    lease = fit_lock(folder) if action == "fit" else nullcontext()
    with lease, recording(folder, nodes, cfg.get("monitoring")):
        return _run(action, folder, cfg, resume=resume)


def budget_expired(store, seconds, completed):
    last = store.latest("probe-progress", 1)
    detail = last[0] if last else {}
    row = dict(seconds=seconds, complete_layouts=len(completed), partial=True, last_progress=detail)
    store.append("probe-timeout", row)
    print(f"[probe] budget expired after {seconds}s, completed layouts={len(completed)}, "
          f"last stage={detail.get('stage', 'setup')}", file=sys.stderr, flush=True)


def _run(action, folder, cfg, *, resume=False):
    start = time.monotonic()
    previous_alarm = None
    store = MetricsLog(folder / "training.sqlite3")
    store.append("state", dict(phase="starting", action=action, resume=resume))
    try:
        from ..train_preflight import check

        pool = folder / "preflight-pool.json"
        save(pool, dict(cluster=dict(workers=cfg["peers"])))
        preflight = cfg.get("preflight", {})
        print(f"[preflight] action={action} ranks={1 + len(cfg['peers'])}", file=sys.stderr, flush=True)
        health = check(pool, preflight.get("required_free_gib"), folder / "preflight.json",
              observer_commands=preflight.get("observer_commands"),
              require_quiet=preflight.get("require_quiet", True),
              purge=cfg.get("purge_override", preflight.get("purge", "auto")),
              physical_target=cfg.get("physical_memory_target"), for_probe=action == "probe")
        if action == "probe":

            def timeout(*_):
                raise ProbeBudgetExpired("Dataset probe reached its wall-time budget")

            seconds = cfg["probe"].get("seconds", 360)
            if type(seconds) not in (float, int) or not 0 < seconds <= 600:
                raise ValueError("Probe seconds must be in (0, 600]")
            if isinstance(health, dict) and health.get("shortfall_ranks"):
                ranks = health["shortfall_ranks"]
                _progress(store, "reserve_shortfall", ranks=ranks, completed_steps=0, remaining_s=seconds)
                raise ProbeCapacityError(f"Insufficient physical free reserve on ranks {ranks} after recheck. "
                                         "Wait for real headroom and retry in a fresh run directory.")
            _progress(store, "setup", budget_s=seconds)
            previous_alarm = signal.signal(signal.SIGALRM, timeout)
            deadline = time.monotonic() + seconds
            signal.setitimer(signal.ITIMER_REAL, seconds)
            cfg["probing"] = True
            cfg["probe_only"] = True
        elif action == "audit":
            cfg.update(layout_audit=True, audit_positions=True, audit_numerics=True, probe_only=True)
        elif action == "fit":
            cfg["audit_positions"] = True
        if thermal_pressure() in ("serious", "critical"):
            raise RuntimeError("Local thermal pressure is too high for training")
        from ..metal import metal_failures

        detect = metal_failures(
            [folder / "coordinator.log", *(folder / (n["name"] + ".log") for n in cfg["peers"])]
        )
        if action == "fit":
            print("[fit] loading prepared replicas and data", file=sys.stderr, flush=True)
        with prevent_idle_sleep(), closing(ActiveGroup(cfg, cfg["peers"], folder)) as group:
            if (action == "probe" and cfg.get("probe_policy") == POLICY and
                    any(m.get("probe_policy") != POLICY for m in group.members)):
                raise ValueError("Install the same probe-capable Lulouchi build on every prepared node")
            if "mps_cleanup" in cfg and any(m.get("mps_cleanup") != cfg["mps_cleanup"] for m in group.members):
                raise ValueError("All participating ranks must support the selected MPS cleanup policy")
            if qualified := cfg.get("qualification"):
                from ..prepare.qualification import verify_members
                verify_members(cfg["names"], group.members, qualified)
            if action == "probe":
                for rank, member in enumerate(group.members):
                    if margin := member.get("probe_margin"):
                        store.append("probe-margin", dict(margin, rank=rank))
                        print(f"[probe] rank={rank} physical margin={margin['remaining_gib']:+.2f} GiB "
                              f"model+grad estimate={margin['model_and_grad_bytes']/2**30:.2f} GiB "
                              "plus activations, optimizer, caches and loaders. Capacity unconfirmed.",
                              file=sys.stderr, flush=True)
            size = group.members[0]["samples"]
            if size < max(3, len(group.members)):
                raise ValueError("Dataset is too small for the configured pool")
            store.append(
                "setup", dict(members=group.members, loaders=group.prime_loaders(min(32, size // 3)))
            )
            store.append("state", dict(action=action, phase="running"))
            timed_out = False
            if action == "probe":
                try:
                    best = probe(group, cfg, store, detect, deadline=deadline)
                    _check_deadline(deadline)
                except ProbeBudgetExpired:
                    timed_out = True
                    completed = store.latest("trials", 10_000)
                    budget_expired(store, seconds, completed)
                    if not completed:
                        raise
                    best = select_workload_plan(completed, cfg)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if cfg.get("require_shard_probe"):
                    from ..prepare.qualification import measured_shards
                    candidates = store.latest("trials", 10_000)
                    splits = sorted({tuple(row["shards"]) for row in candidates
                                     if within_memory(row, cfg.get("physical_memory_target"))})
                    best = dict(best, shard_probe=dict(splits=[list(split) for split in splits],
                                                      candidates=candidates, timed_out=timed_out))
                    if not measured_shards(cfg, best):
                        if timed_out:
                            raise ProbeBudgetExpired("Budget expired before two safe splits qualified")
                        raise RuntimeError("Short probe did not finish the required measured shard comparison")
                save(folder / "selection.json", best)
                last = store.latest("probe-progress", 1)
                _progress(store, "selected", shards=best["shards"], microbatches=best["microbatches"],
                          completed_steps=last[0].get("completed_steps") if last else None,
                          remaining_s=0 if timed_out else (last[0].get("remaining_s") if last else None),
                          images_s=round(best["images_s"], 2), wait_s=round(best["root_wait_s"], 3),
                          partial=timed_out)
            elif action == "audit":
                from ..misc.layout_audit import run as run_audit
                result = run_audit(group, cfg, folder, detect, update)
            elif "elastic" in cfg:
                from .elastic import fit_elastic
                result = fit_elastic(group, cfg, store, folder, detect)
            else:
                result = fit(group, cfg, store, folder, detect, resume=resume)
            if cfg.get("mps_cleanup") == "benchmark":
                from ..mps_cleanup import record_job_finish
                record_job_finish(group, store, timed_out=timed_out)
        store.append(
            "state",
            dict(
                phase="complete",
                action=action,
                process_s=time.monotonic() - start,
                result=best if action == "probe" else result,
            ),
        )
    except BaseException as exc:
        phase = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        if isinstance(exc, ProbeBudgetExpired):
            kind = "probe_budget"
            if not store.latest("probe-timeout", 1):
                budget_expired(store, seconds, store.latest("trials", 10_000))
        elif isinstance(exc, (EOFError, ConnectionError, TimeoutError)):
            kind = "link"
        elif isinstance(exc, (ProbeCapacityError, ResourceGuardError, torch.OutOfMemoryError)):
            kind = "resource"
        else:
            kind = "training"
        store.append("state", dict(phase=phase, action=action, error=str(exc), failure_kind=kind))
        raise
    finally:
        if previous_alarm is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_alarm)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), resume="--resume" in sys.argv[3:],
        purge=sys.argv[sys.argv.index("--purge")+1] if "--purge" in sys.argv[3:] else None)
