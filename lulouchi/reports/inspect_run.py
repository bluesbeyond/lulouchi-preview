"""Inspect recorded runs without starting the workload or contacting a worker."""

from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from statistics import mean

from ..monitoring.metrics_log import readonly_connection


def records(path, query, values=()):
    with closing(readonly_connection(path)) as database:
        return [(stamp, json.loads(payload)) for stamp, payload in database.execute(query, values)]


def fixed_rows(run, stream):
    return records(run / "training.sqlite3", "SELECT at,payload FROM records WHERE stream=? ORDER BY id", (stream,))


def verify_ranges(rows, first, stop):
    cursor = 0
    for step, row in enumerate(rows, start=1):
        if (row["step"], row[first]) != (step, cursor) or row[stop] <= cursor:
            raise ValueError(f"Duplicate or missing committed range at step {step}")
        ranks = row.get("ranks", [])
        if ranks and sum(rank["count"] for rank in ranks) != row[stop] - cursor:
            raise ValueError(f"Rank counts mismatch at step {step}")
        if ranks and any("sample_start" in rank for rank in ranks) and not all(
                "sample_start" in rank and "sample_stop" in rank for rank in ranks):
            raise ValueError(f"Incomplete rank coverage at step {step}")
        ranked_positions = ranks if ranks and "sample_start" in ranks[0] else []
        for rank in ranked_positions:
            if rank["sample_start"] != cursor or rank["sample_stop"] - cursor != rank["count"]:
                raise ValueError(f"Rank coverage mismatch at step {step}")
            cursor = rank["sample_stop"]
        if ranked_positions and cursor != row[stop]:
            raise ValueError(f"Rank coverage mismatch at step {step}")
        cursor = row[stop]
    return cursor


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def adaptive(run):
    status = json.loads((run / "adaptive-status.json").read_text())
    generations = json.loads((run / "checkpoints.json").read_text())["generations"]
    active = generations[0]
    rows = [row for _, row in records(run / "adaptive-steps.sqlite3", "SELECT step, record FROM steps ORDER BY step")]
    cursor = verify_ranges(rows, "first", "stop")
    if (len(rows), cursor) != (active["step"], active["cursor"]):
        raise ValueError("Latest generation and committed ledger disagree")
    for entry in generations:
        if digest(run / f"checkpoint-{entry['slot']}.pt") != entry["sha256"]:
            raise ValueError(f"Checkpoint digest mismatch at step {entry['step']}")
    events = run / "adaptive-events.jsonl"
    history = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    return dict(phase=status["phase"], samples=cursor, updates=len(rows), checkpoint_sha256=active["sha256"],
                checkpoint_steps=[entry["step"] for entry in generations],
                effective_batches=sorted({row["effective_batch"] for row in rows}),
                physical_batches=sorted({row["physical_batch"] for row in rows}),
                events=[{key: event[key] for key in ("action", "kind", "step", "cursor", "attempt") if key in event}
                        for event in history])


def balance_events(run):
    """Keep the trigger separate from the outcome, including for older receipts."""
    events = []
    for _, item in fixed_rows(run, "balance"):
        row = {k: item[k] for k in (
            "after_step", "action", "rank", "reason", "next_sample", "next_shards", "next_microbatches",
            "donor", "peak", "sustained_seconds", "recent_updates", "window", "line", "decision_reasons",
            "tested_shards", "tested_microbatches", "reassess", "shards", "microbatches") if k in item}
        for key in ("before", "after"):
            if key in item:
                block = item[key]
                view = {k: block[k] for k in ("step_seconds", "coordinator_wait", "arrival_gap", "arrivals",
                                              "updates", "physical_calls", "peak", "high") if k in block}
                if block.get("step_seconds") and item.get("shards"):
                    view["images_s_at_median_step"] = sum(item["shards"]) / block["step_seconds"]
                row[key] = view
        events.append(row)
    return events


def fixed(run):
    steps = fixed_rows(run, "steps")
    rows = [row for _, row in steps]
    exact = bool(rows) and "sample_start" in rows[0]
    for row in rows:
        if "sample_start" not in row:
            row["sample_start"] = row["images"] - sum(row["shards"])
            row["sample_stop"] = row["images"]
        if row["images"] != row["sample_stop"]:
            raise ValueError("Cumulative image count disagrees with the committed range")
    cursor = verify_ranges(rows, "sample_start", "sample_stop")
    stamp, status = fixed_rows(run, "state")[-1]
    result = status.get("result", {})
    checkpoint = run / "last.pt"
    widths = sorted({len(row.get("ranks", [])) for row in rows})
    events = [{key: event[key] for key in ("phase", "from_phase", "after_step", "next_sample",
               "shards", "micro", "gain", "noise", "retry_samples", "failure") if key in event}
              for _, event in fixed_rows(run, "elastic")]
    return dict(phase=status["phase"], samples=cursor, updates=len(rows), rank_counts=widths,
                last_batch=rows[-1]["sample_stop"] - rows[-1]["sample_start"] if rows else 0,
                first_layout=dict(shards=rows[0].get("shards"), microbatches=rows[0].get("micro"),
                                  physical_calls=[r.get("physical_calls") for r in rows[0].get("ranks", [])]) if rows else None,
                recovery=[{k: r[k] for k in ("action", "attempt", "step", "cursor", "previous_cursor") if k in r}
                          for _, r in fixed_rows(run, "recovery")],
                coverage="rank_positions" if exact else "committed_counts",
                start_utc=utc(steps[0][0] - rows[0]["step_s"]) if steps else None, end_utc=utc(stamp),
                train_seconds=result.get("train_s"), images_per_second=result.get("images_s"),
                checkpoint_sha256=digest(checkpoint) if checkpoint.is_file() else None,
                events=events, membership=membership(events, cursor))


def membership(events, cursor):
    admitted = removed = readmitted = reverted = retried = False
    for event in events:
        phase = event["phase"]
        if phase == "admitted":
            readmitted |= removed
            admitted = True
        elif phase == "removed" and admitted:
            removed = True
        elif phase == "reverted":
            reverted |= "gain" in event
            if event.get("failure") in ("timeout", "disconnect") and event.get("retry_samples"):
                retried |= cursor >= event["next_sample"] + event["retry_samples"]
    return dict(admitted=admitted, removed_after_admission=removed, readmitted=readmitted,
                measured_trial_reverted=reverted, transport_retry_committed=retried)


def utc(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")


def resources(path, *, limit=12, since=None, until=None):
    def instant(value):
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("Use an ISO timestamp with a UTC offset or Z")
        return stamp.timestamp()
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    query = "SELECT at,payload FROM records WHERE stream='resources'"
    args = []
    for op, value in ((">=", since), ("<", until)):
        if value:
            query += f" AND at {op} ?"
            args.append(instant(value))
    if len(args) == 2 and args[0] >= args[1]:
        raise ValueError("--until must be later than --since")
    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        args.append(limit)
    rows = records(path, query, args)

    def node_info(index, node):
        state = node.get("telemetry_state")
        if not state:
            state = "online" if node.get("online") else "unknown"
        fields = ("online", "mps_ready", "memory_available", "memory_total", "physical_free_bytes",
                  "inactive_bytes", "speculative_bytes", "compressed_bytes", "pressure_level",
                  "swapins", "swapouts", "gpu_pct", "cpu_pct", "thermal_pressure", "tx_bps", "rx_bps")
        missing = [k for k in fields if node.get(k) is None]
        return dict(node="Coordinator" if node.get("role") == "controller" else f"Worker {index}",
                    telemetry_state=state, missing=missing,
                    **{key: node[key] for key in fields if key in node})

    return [dict(at_utc=datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                 nodes=[node_info(i, node) for i, node in enumerate(row["nodes"])])
            for stamp, row in reversed(rows)]


def probe_status(run, has_selection):
    """Extract portable evidence without copying exception text, hosts or local paths."""
    def latest(stream):
        rows = fixed_rows(run, stream)
        return rows[-1][1] if rows else {}

    timed = latest("probe-timeout")
    state = latest("state")
    health = preflight(run) if (run / "preflight.json").is_file() else {}
    margins = [item for _, item in fixed_rows(run, "probe-margin")]
    rejects = []
    for stamp, item in fixed_rows(run, "probe-rejection"):
        row = {k: item[k] for k in ("trial", "window", "shards", "microbatches", "ranks", "phase") if k in item}
        row["at_utc"] = utc(stamp)
        evidence = item.get("evidence", [])
        if evidence:
            row.update(evidence=evidence, cause=sorted({e["kind"] for e in evidence}))
        elif item.get("reason") in {"incomplete_or_unsafe_memory", "previous_ceiling",
                                    "superseded_by_lower_ceiling", "repeated_layout"}:
            row["cause"] = [item["reason"]]
        else:
            row["cause"] = ["unattributed_limit" if item.get("ranks") else "unspecified"]
        rejects.append(row)
    status = "complete_with_rejections" if rejects else "complete"
    failure = state.get("failure_kind")
    retry = None
    if timed:
        failure = "probe_budget"
        retry = "Raise probe.seconds up to 600 if needed. Repeat prepare probe in a fresh directory."
        status = "partial"
    if not has_selection or state.get("phase") in ("failed", "interrupted"):
        status = "no_plan"
        if health.get("ready") is False:
            failure = "preflight"
        elif health.get("shortfall_ranks") and not failure:
            failure = "resource"
        if not timed and failure == "preflight":
            retry = "Review inspect preflight and the coordinator log. "
            if health.get("process_ranks"):
                retry += (f"Check the unrecognized process on ranks {health['process_ranks']}. "
                          "Wait for other work to finish. ")
            retry += "Resolve all preflight blocks before repeating prepare probe in a fresh directory."
        elif not timed and health.get("shortfall_ranks") and failure == "resource":
            retry = ("Review inspect preflight. Wait for real free memory to recover. Keep the same safety limits "
                     "and repeat prepare probe in a fresh run directory. Do not force a system purge.")
        elif not timed:
            retry = ("Inspect preflight and rank margins. Wait for real free memory or reduce a limiting microbatch. "
                     if failure == "resource" else "Review the private coordinator log and connectivity. ")
            retry += "Repeat prepare probe in a fresh directory."
    progress = latest("probe-progress")
    if timed:
        progress = dict(progress, remaining_s=0, budget_s=timed.get("seconds"))
    brief = [{k: r[k] for k in ("trial", "shards", "microbatches", "ranks") if k in r} for r in rejects]
    return dict(status=status, partial=bool(timed) or status == "no_plan", failure_kind=failure,
                preflight=health or None, shortfall_ranks=health.get("shortfall_ranks", []),
                plan_qualified=status in ("complete", "complete_with_rejections"),
                margins=margins, rejections=brief, rejection_details=rejects, retry=retry, timeout=timed or None,
                last_progress=progress, completed_layouts=len(fixed_rows(run, "trials")))


def probe(run):
    session = json.loads((run / "session.json").read_text())
    summary = probe_status(run, (run / "selection.json").is_file())
    if summary["status"] == "no_plan":
        return dict(summary, nodes=len(session.get("names", [])) or 1 + len(session.get("peers", [])), trials=[])
    setup = fixed_rows(run, "setup")[-1][1]
    selection = json.loads((run / "selection.json").read_text())
    # The published plan adds qualification metadata to the measured trial.
    measured_selection = {key: value for key, value in selection.items()
                          if key not in ("selection_reason", "shard_probe")}
    timed = [row for _, row in fixed_rows(run, "probe-step") if not row["warmup"]]
    trials = []
    for trial, (_, row) in enumerate(fixed_rows(run, "trials"), start=1):
        steps = [step for step in timed if step["trial"] == row.get("trial", trial)]
        batch = sum(row["shards"])
        if len(steps) != row["replicates"] or any(step["shards"] != row["shards"] or
                step.get("micro",row["microbatches"]) != row["microbatches"] for step in steps):
            raise ValueError("Probe step ledger and candidate summary disagree")
        rates = [batch / step["step_s"] for step in steps]
        rank_measurements = []
        physical = row.get("physical_used_fraction")
        for index, (count, micro) in enumerate(zip(row["shards"], row["microbatches"], strict=True)):
            ranks = [step["ranks"][index] for step in steps]
            stats = dict(samples=count, share_pct=100 * count / batch, microbatch=micro,
                         load_wait_s=mean(rank["loader_wait_s"] for rank in ranks),
                         mps_compute_s=mean(rank["mps_forward_s"] + rank["mps_backward_s"] for rank in ranks),
                         gradient_arrival_s=mean(rank["gradient_delivery_s"] for rank in ranks))
            if "rank_wait_s" in row:
                stats["rank_wait_s"] = row["rank_wait_s"][index]
            if physical is not None:
                # Keep the historical key for consumers of the average peak.
                stats["physical_peak_pct"] = 100 * physical[index]
            if row.get("max_physical_used_fraction") is not None:
                stats["maximum_occupied_pct"] = 100 * row["max_physical_used_fraction"][index]
            calls = ranks[0].get("physical_calls")
            if calls and all(r.get("physical_calls") == calls for r in ranks):
                stats["physical_calls"] = calls
            for counter in ("request_bytes", "response_bytes"):
                values = [rank[counter] for rank in ranks if counter in rank]
                if values:
                    stats[counter] = round(mean(values))
            rank_measurements.append(stats)
        trials.append(dict(shards=row["shards"], microbatches=row["microbatches"], effective_batch=batch,
                           images_per_second=row["images_s"], timed_updates=len(steps),
                           observed_rate_range=row.get("observed_rate_range", [min(rates), max(rates)]),
                           rate_scope="window" if "observed_rate_range" in row else "update",
                           coordinator_wait_s=row["root_wait_s"],
                           arrival_gap_s=row.get("arrival_gap_s"),
                           ranks=rank_measurements, selected=row == measured_selection, origin=row.get("origin")))
    if sum(trial["selected"] for trial in trials) != 1:
        raise ValueError("Expected one published selection in the probe ledger")
    if selection.get("shard_probe", {}).get("timed_out"):
        summary.update(status="partial", partial=True, failure_kind="probe_budget")
    members = setup["members"]
    if session.get("require_native_mps") and (len(members) != len(selection["shards"])
            or any(m.get("mps_cpu_fallback") is not False for m in members)):
        raise ValueError("Missing native MPS evidence for one or more ranks")
    contract = {k: session.get(k) for k in ("workload", "loader_workers", "audit_numerics", "mps_cleanup",
                                           "physical_memory_target", "mps_limit_bytes", "require_native_mps")}
    contract.update(precision=session.get("precision", "fp32"), data_source=session.get("data_source", "node"))
    contract_hash = sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return dict(summary, workload_sha256=contract_hash,
                mps_cpu_fallback=[m.get("mps_cpu_fallback") for m in members],
                nodes=len(selection["shards"]), manifest=session["manifest"], code_digest=session["code_digest"],
                env_key=session["env_key"], seed=session["seed"], initial_model=setup["members"][0]["model"],
                selection_reason=selection.get("selection_reason"), trials=trials)


def compare(runs, min_gain):
    measurements = [probe(run) for run in runs]
    if any(row["partial"] for row in measurements):
        raise ValueError("Repeat partial probes before recommending a topology")
    if sorted(row["nodes"] for row in measurements) != [1, 2, 3]:
        raise ValueError("Supply one single-, one pair-, and one three-Mac probe")
    identities = {tuple(row[key] for key in ("manifest", "code_digest", "env_key", "seed", "initial_model", "workload_sha256")) for row in measurements}
    batches = {trial["effective_batch"] for row in measurements for trial in row["trials"]}
    if len(identities) != 1 or len(batches) != 1:
        raise ValueError("Compare only an identical dataset, model, seed, code, environment and effective batch")
    winners = {row["nodes"]: next(trial for trial in row["trials"] if trial["selected"]) for row in measurements}
    incumbent = 1
    for nodes in (2, 3):
        lower = winners[nodes]["observed_rate_range"][0]
        upper = winners[incumbent]["observed_rate_range"][1]
        if lower > upper * (1 + min_gain):
            incumbent = nodes
    return dict(recommended_nodes=incumbent, min_gain=min_gain, effective_batch=batches.pop(),
                measured_winners=winners, note="Short-probe recommendation. Confirm with repeated end-to-end fits.")


def compare_fit(runs, *, verify_slots=False):
    """Compare like-for-like completed prepared fits. Reject probe and mixed-work records."""
    if len(runs) < 2:
        raise ValueError("Supply at least two completed fit directories, baseline first")
    measurements = []
    reference = None
    for run in runs:
        session = json.loads((run / "session.json").read_text())
        timing = json.loads((run / "timing.json").read_text())
        result = fixed(run)
        if verify_slots:
            verify_fixed(run, result)
        if (result["phase"] != "complete" or "elastic" in session or not result["checkpoint_sha256"]
                or timing.get("exit_code") != 0 or not result["train_seconds"]):
            raise ValueError("A completed fixed fit with a checkpoint and timing is required")
        rows = [row for _, row in fixed_rows(run, "steps")]
        setup = fixed_rows(run, "setup")[0][1]["members"]
        batch = sum(session["initial_shards"])
        identity = [session[k] for k in ("manifest", "code_digest", "env_key", "seed", "workload")]
        identity.extend([session.get("precision","fp32"),session.get("loader_workers"),
                         session.get("data_source","node"),session.get("audit_numerics",False),
                         setup[0]["model"],batch,[(r["sample_start"],r["sample_stop"],r["loss_units"])
                                                for r in rows]])
        if reference is not None and identity != reference:
            raise ValueError("Incompatible data, code, seed, model, environment, batching or sample ledger")
        reference = identity
        if (result["samples"] != setup[0]["samples"] or any(
                len(r["ranks"]) != len(setup) or r["shards"] != [item["count"] for item in r["ranks"]]
                or any("sample_start" not in item for item in r["ranks"]) for r in rows)):
            raise ValueError("Expected full dataset coverage and verified rank positions")
        checkpoint = run / "fit-checkpoints" / "checkpoints.json"
        latest = json.loads(checkpoint.read_text())["generations"][0]
        if (latest["sha256"],latest["cursor"],latest["step"]) != (
                result["checkpoint_sha256"],result["samples"],result["updates"]):
            raise ValueError("Final checkpoint differs from the ledger")
        elapsed = timing["total_process_s"]
        if not elapsed > 0:
            raise ValueError("Missing fit process time")
        train = result["train_seconds"]
        count = result["samples"]
        measurements.append(dict(nodes=len(setup), images_s=count/train, train_seconds=train,
                                 fit_seconds=elapsed, fit_images_s=count/elapsed, attempts=timing["attempts"],
                                 timeline=json.loads((run / "timeline.json").read_text())
                                 if (run / "timeline.json").is_file() else None,
                                 mean_arrival_gap_s=(mean(r["delivery_spread_s"] for r in rows)
                                                     if all("delivery_spread_s" in r for r in rows) else None),
                                 mean_wait_s=mean(r["sync_wait_s"] for r in rows),
                                 wait_fraction=sum(r["sync_wait_s"] for r in rows)/train,
                                 rank_samples=[sum(r["ranks"][i]["count"] for r in rows)
                                               for i in range(len(setup))],
                                 last_loss=rows[-1]["loss"],checkpoint_sha256=result["checkpoint_sha256"]))
    baseline = measurements[0]
    for item in measurements:
        item["training_speedup"] = item["images_s"]/baseline["images_s"]
        item["fit_speedup"] = baseline["fit_seconds"]/item["fit_seconds"]
        item["fit_time_saved_s"] = baseline["fit_seconds"] - item["fit_seconds"]
    return dict(phase="complete",samples=count,updates=len(rows),effective_batch=batch, fits=measurements,
                timing_scope="Prepared fit subprocess including automatic retries. Excludes sync, env and probe.")


def audit_rows(rows):
    """Compare row order independently of the partition used for the backward pass."""
    result = []
    for row in rows:
        ranks = row["ranks"]
        numerics = row.get("numerics", {})
        fields = ("gradients_sha256", "bn_buffers_sha256", "model_sha256", "optimizer_sha256")
        if not all(numerics.get(k) for k in fields) or any(
                len(r.get("sample_sha256", [])) != r["count"] or
                len(r.get("input_sha256", [])) != len(r["physical_calls"]) or
                sum(r["physical_calls"]) != r["count"] for r in ranks):
            raise ValueError("Missing row or state evidence. Use the revised audited dense image workload.")
        result.append(dict(
            inputs=[v for r in ranks for v in r["sample_sha256"]],
            calls=[v for r in ranks for v in r["physical_calls"]],
            rank_calls=[r["physical_calls"] for r in ranks],
            call_inputs=[v for r in ranks for v in r["input_sha256"]],
            denominator=row["loss_units"], loss=row["loss"], bn_layers=numerics["bn_layers"],
            gradient_l2=numerics["gradient_l2"], **{k: numerics[k] for k in fields}))
    return result


def compare_audits(runs, *, verify_slots=False):
    """Validate the ledger and report first divergent steps without printing hashes or data."""
    summary = compare_fit(runs, verify_slots=verify_slots)
    if summary["updates"] == 0:
        raise ValueError("An audited comparison needs committed updates")
    comparisons = []
    for i, run in enumerate(runs):
        rows = audit_rows([row for _, row in fixed_rows(run, "steps")])
        if i == 0:
            reference = rows
            continue
        differences = {}
        for step, (left, right) in enumerate(zip(reference, rows, strict=True), start=1):
            for key in left:
                if left[key] != right[key]:
                    differences.setdefault(key, step)
        comparisons.append(dict(run_index=i, first_difference=differences, matched=not differences))
    return dict(phase="complete", samples=summary["samples"], updates=summary["updates"],
                comparisons=comparisons, matched=all(r["matched"] for r in comparisons))



def compare_layouts(runs):
    """Compare the same ordered serial reference on one coordinator across topologies."""
    reports = [json.loads((run / "audit.json").read_text()) for run in runs]
    if len(reports) < 2 or len({r["nodes"] for r in reports}) != len(reports):
        raise ValueError("Provide controls from two or three distinct node counts")
    reference, deltas, mismatches = {}, [], []
    for report in reports:
        if (any(report[k] != reports[0][k] for k in ("seed", "initial_model", "manifest"))
                or (report["atol"], report["rtol"]) != (1e-6, 1e-5)):
            raise ValueError("Use the same control manifest, seed, initial state and fixed FP32 limits")
        rows = {(r["bn"], r["layout"]): r for r in report["checks"]}
        modes = ("training", "frozen")
        if len(report["checks"]) != 6 or set(rows) != {
                (mode, label) for mode in modes for label in ("selected", "matched", "tail")}:
            raise ValueError("Expected six distinct controls")
        nodes = report["nodes"]
        for (mode, label), row in rows.items():
            count = 7 if label == "tail" else 8
            calls = sum(row["calls"], [])
            expected = [2, 2, 2, 1 if count == 7 else 2]
            if (sum(calls) != count or len(row["calls"]) != nodes or row["denominator"] != count
                    or row["sample_start"] != (121 if count == 7 else 0)
                    or row["sample_stop"] != (128 if count == 7 else 8)
                    or (label != "selected" and calls != expected) or row["updates"] != 1):
                raise ValueError("Unexpected call boundaries, interval or denominator")
            key = (mode, label)
            control = dict(inputs=row["inputs_sha256"])
            if label != "selected":
                control.update(loss=row["serial_loss"], **row["serial_state_sha256"])
            before = reference.setdefault(key, control)
            differences = [k for k, v in control.items() if before.get(k) != v]
            if row["inputs_sha256"] != rows["training", "tail" if count == 7 else "matched"]["inputs_sha256"]:
                differences.append("within_run_inputs")
            if not (row["passed"] and row["inputs_calls_denominator_match"] and report["passed"]):
                differences.append("distributed_control")
            if differences:
                mismatches.append(dict(nodes=nodes, layout=label, bn=mode, fields=differences))
        deltas.append(dict(nodes=nodes, **{mode: rows[mode, "selected"]["serial_loss"]
                                          - rows[mode, "matched"]["serial_loss"] for mode in modes}))
    return dict(matched=not mismatches, differences=mismatches, selected_minus_matched_serial_loss=deltas)


def probe_diagnostics(result):
    """Only render portable receipt fields. Do not echo raw exceptions."""
    lines = []
    if result.get("status"):
        lines.append(f"Status {result['status']} · plan qualified={result.get('plan_qualified', False)}")
    for row in (result.get("preflight") or {}).get("readings", []):
        margin = row.get("probe_margin", {})
        text = f"Rank {row['rank']} · {row['window']} · ready={row['ready']} · cache={row['status']}"
        if "minimum_free_fraction" in row:
            text += f" · minimum real free {row['minimum_free_fraction']:.2%}"
        if "remaining_gib" in margin:
            gib = margin["remaining_gib"]
            text += f" · min margin {gib:+.2f} GiB · shortfall {max(0, -gib):.2f} GiB"
        if "duration_s" in row:
            text += f" · cache request {row['duration_s']:.3f} s"
        lines.append(text)
    progress = result.get("last_progress", {})
    if result.get("timeout"):
        observed = result["timeout"].get("last_progress", {})
        progress = {**observed, **progress}
    if progress:
        lines.append(" · ".join(f"{key}={progress[key]}" for key in (
            "stage", "budget_s", "completed_steps", "pending_steps", "eta_s", "eta_scope", "remaining_s",
            "budget_at_risk", "advice") if key in progress))
    for rejected in result.get("rejection_details", []):
        text = (f"Trial {rejected.get('trial', '?')} · ranks {rejected.get('ranks', [])} · "
                f"{rejected.get('at_utc', '')} · {', '.join(rejected['cause'])}")
        for item in rejected.get("evidence", []):
            text += " · " + item.get("stage", "unknown stage")
            if item.get("over_bytes") is not None:
                text += f" · over by {item['over_bytes']/2**30:.2f} GiB"
        lines.append(text)
    return "".join(f"<p>{escape(line)}</p>" for line in lines)


def probe_html(result):
    if "measured_winners" in result:
        count = result["recommended_nodes"]
        title = "Short-probe recommendation"
        trials = result["measured_winners"].values()
        note = result["note"]
    else:
        count = result["nodes"]
        title = "Short probe"
        trials = result["trials"]
        note = "Each window starts from the same initial model, with one warmup and three timed updates."
        if result.get("status") == "no_plan":
            note = "No usable plan. " + result["retry"]
        elif result.get("partial"):
            note += " The probe budget expired. Do not use this partial selection for training."
        if result.get("rejections"):
            note += f" Rejected trials or windows: {len(result['rejections'])}."
        reasons = {
            "throughput_and_rank_wait": "Among measured layouts within 1% of the fastest eligible rate, the probe favored lower rank wait.",
            "memory_and_arrival": "The selected layout was near the configured memory target and minimized gradient arrival spread.",
            "throughput_outside_target": "No layout met the memory target band on every rank. The displayed selection had the highest measured throughput.",
            "repeatable_gain": "The selected layout cleared the configured repeatable gain threshold.",
            "retained_start": "The starting layout was retained because no alternative cleared the configured gain threshold.",
            "measured_throughput": "The selected layout had the highest measured throughput.",
        }
        if reason := reasons.get(result.get("selection_reason")):
            note = f"{note} {reason}"
    heading = f"{title} · {count} {'Mac' if count == 1 else 'Macs'}"
    cards = []
    for trial in trials:
        share = "".join(f'<span style="flex:{rank["samples"]}">{rank["share_pct"]:.3g}%</span>' for rank in trial["ranks"])
        memory = [f"{rank['physical_peak_pct']:.1f}%" if "physical_peak_pct" in rank else "Unavailable"
                  for rank in trial["ranks"]]
        maxima = [f"{r['maximum_occupied_pct']:.1f}%" if "maximum_occupied_pct" in r else "Unavailable"
                  for r in trial["ranks"]]
        waits = [f"{rank['rank_wait_s']:.3f}" if "rank_wait_s" in rank else "Unavailable"
                 for rank in trial["ranks"]]
        ranks = "".join(
            f"<tr><th>{'Coordinator' if index == 0 else f'Worker {index}'}</th>"
            f"<td>{rank['samples']}</td><td>{rank['microbatch']}</td><td>{memory[index]}</td>"
            f"<td>{maxima[index]}</td><td>{rank['load_wait_s']:.3f}</td>"
            f"<td>{rank['mps_compute_s']:.3f}</td><td>{rank['gradient_arrival_s']:.3f}</td><td>{waits[index]}</td></tr>"
            for index, rank in enumerate(trial["ranks"])
        )
        lower, upper = trial["observed_rate_range"]
        label = " + ".join(str(value) for value in trial["shards"])
        label_status = "Diagnostic only" if result.get("partial") else "Selected within this topology"
        badge = f'<span class="pick">{label_status}</span>' if trial["selected"] else ""
        origin = f" · {escape(trial['origin'])}" if trial.get("origin") else ""
        gap = trial.get("arrival_gap_s")
        arrival = f" · arrival gap {gap:.3f} s/update" if gap is not None else ""
        cards.append(
            f"<section><h2>{label} samples{origin} {badge}</h2>"
            f"<div class='share-label'>Sample share by rank</div><div class='share'>{share}</div>"
            f"<p><strong>{trial['images_per_second']:.3f} images/s</strong> · {trial['rate_scope']} range {lower:.3f}–{upper:.3f}"
            f" · coordinator wait {trial['coordinator_wait_s']:.3f} s/update{arrival}</p>"
            "<table><thead><tr><th>Rank</th><th>Samples</th><th>Microbatch</th><th>Mean occupancy peak</th><th>Maximum occupancy</th>"
            f"<th>Load wait (s)</th><th>MPS compute (s)</th><th>Gradient arrival (s)</th><th>Rank wait (s)</th></tr></thead><tbody>{ranks}</tbody></table></section>"
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(heading)}</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#eef3ef;color:#142621;font:16px system-ui}}
main{{max-width:1020px;margin:auto;padding:28px 24px}} h1,h2{{margin:0}} p{{color:#405550}}
section{{border:1px solid #ccdcd4;border-radius:10px;background:#fff;padding:14px 20px;margin-top:12px}}
.share{{display:flex;overflow:hidden;border-radius:4px;margin:8px 0;font-size:12px;color:#fff;text-align:center}}
.share-label{{margin-top:8px;font-size:12px;color:#405550}}
.share span{{padding:3px;background:#216752}} .share span:nth-child(2){{background:#315f8d}}
.share span:nth-child(3){{background:#75533c}} .pick{{color:#216752;font-size:13px;font-weight:600}}
table{{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}}
td,th{{padding:4px;border-bottom:1px solid #e1e9e4}} table thead{{font-size:13px}}
</style><main><h1>{escape(heading)}</h1><p>{escape(note)}</p>{probe_diagnostics(result)}{''.join(cards)}</main></html>"""


def preflight(path):
    """Expose policy decisions without host names, task commands or addresses."""
    if path.is_dir():
        path = path / "preflight.json"
    report = json.loads(path.read_text())
    rows = []
    for window, nodes in (("initial", report.get("previous_window", [])), ("final", report["nodes"])):
        for rank, node in enumerate(nodes):
            disk = node.get("disk_cache", {})
            data = dict(window=window, rank=rank, ready=node["ready"],
                        mode=disk.get("mode"), status=disk.get("status", "no_reading"),
                        attempted=disk.get("attempted", False))
            for k in ("requested_free_bytes", "duration_s", "free_change_bytes", "exit_code"):
                if k in disk:
                    data[k] = disk[k]
            fields = ("physical_free_bytes", "inactive_bytes", "file_backed_bytes", "speculative_bytes",
                      "compressed", "pressure", "swapins", "swapouts")
            for point in ("before", "after"):
                if point in disk:
                    data[point] = {k: disk[point].get(k) for k in fields}
            if "canary" in node:
                data["mps"] = {k: node["canary"].get(k) for k in ("result", "live", "tensor_after", "driver_after")}
            if "probe_margin" in node:
                data["probe_margin"] = node["probe_margin"]
            samples = node.get("samples", [])
            if samples and node.get("physical_bytes"):
                data["physical_bytes"] = node["physical_bytes"]
                data["minimum_free_fraction"] = min(s["physical_free_bytes"] for s in samples) / node["physical_bytes"]
                data["last"] = {k: samples[-1].get(k) for k in fields}
            rows.append(data)
    if not report["nodes"]:
        raise ValueError("Expected preflight evidence for at least one Mac")
    from ..probe_capacity import reserve_status
    status, ranks = reserve_status(report["nodes"])
    blocked = [index for index, node in enumerate(report["nodes"]) if not node["ready"]]
    # Cache policy can skip for several reasons. Only the final sampling window
    # can attest to an actual process conflict. Keep commands and PIDs local.
    processes = [index for index in blocked if any(
        reason.startswith("PID ") and reason.endswith(" present during sampling")
        for reason in report["nodes"][index].get("reasons", []))]
    return dict(ready=report["ready"], nodes=len(report["nodes"]), readings=rows,
                reserve_status=status, shortfall_ranks=ranks, blocked_ranks=blocked, process_ranks=processes)


def verify_fixed(run, result):
    """Check every rank interval and final slot for a complete prepared fit."""
    from .compare_epochs import verify_epoch

    session = json.loads((run / "session.json").read_text())
    if "elastic" in session:
        raise ValueError("Use inspect elastic for changing membership")
    if result["phase"] != "complete" or not result["checkpoint_sha256"]:
        raise ValueError("A completed fixed fit with a checkpoint is required")
    rows = [row for _, row in fixed_rows(run, "steps")]
    batch = sum(session["plan"]["shards"])
    nodes = len(session["plan"]["shards"])
    if result["rank_counts"] != [nodes] or any(len(row.get("micro", [])) != nodes for row in rows):
        raise ValueError("Unexpected worker count or missing physical widths")
    members = fixed_rows(run, "setup")[0][1]["members"]
    if len(members) != nodes or any(m["samples"] != result["samples"] for m in members):
        raise ValueError("Incomplete dataset or changed worker count")
    result["mps_cpu_fallback"] = [m.get("mps_cpu_fallback") for m in members]
    if session.get("require_native_mps") and any(v is not False for v in result["mps_cpu_fallback"]):
        raise ValueError("Missing native MPS evidence for one or more ranks")
    verify_epoch(rows, result["samples"], batch)
    root = run / "fit-checkpoints"
    latest = json.loads((root / "checkpoints.json").read_text())["generations"][0]
    if (latest["cursor"], latest["step"], latest["sha256"]) != (
            result["samples"], result["updates"], result["checkpoint_sha256"]):
        raise ValueError("Final generation and committed ledger disagree")
    if digest(root / f"checkpoint-{latest['slot']}.pt") != latest["sha256"]:
        raise ValueError("Last checkpoint slot digest mismatch")
    result.update(checkpoint_verified=True, effective_batch=batch, balance=balance_events(run),
                  rank_samples=[sum(s["ranks"][i]["count"] for s in rows) for i in range(nodes)])
    return result
