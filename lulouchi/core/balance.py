"""Trial and verify small changes to a synchronous, fixed-membership plan."""

from collections import deque
from statistics import median
import math

from .rank_cost import bandwidth, costs, device_peaks


def balance_settings(value):
    if value is False:
        return None
    defaults = dict(window=5, excess_updates=3, excess_seconds=15, recovery_margin=0.02)
    if value is True:
        return defaults
    if not isinstance(value, dict) or set(value) - defaults.keys():
        raise ValueError("training.dynamic_balance must be a boolean or a table of balance settings")
    settings = defaults | value
    window, count = settings["window"], settings["excess_updates"]
    seconds, margin = settings["excess_seconds"], settings["recovery_margin"]
    if (type(window) is not int or not 3 <= window <= 30 or type(count) is not int
            or not 2 <= count <= window or type(seconds) not in (int, float) or not 0 < seconds <= 600
            or type(margin) not in (int, float) or not 0 < margin < .1):
        raise ValueError("Invalid duration, frequency, or recovery margin in training.dynamic_balance")
    return settings


def readings(row, line, since):
    peaks, warnings, durations = [], [], []
    for i, rank in enumerate(row["ranks"]):
        capture = sorted([rank["memory"], *rank["samples"]], key=lambda reading: reading["at"])
        occupy = [1 - reading["physical_free_fraction"] for reading in capture]
        high = [used >= line or reading["pressure"] == 2 for used, reading in zip(occupy, capture)]
        for reading, over in zip(capture, high):
            if not over:
                since[i] = None
            elif since[i] is None or reading["at"] < since[i]:
                since[i] = reading["at"]
        peaks.append(max(occupy))
        warnings.append(any(high))
        durations.append(0. if since[i] is None else capture[-1]["at"] - since[i])
    return peaks, warnings, durations


def summarize(rows):
    rank_count = len(rows[0]["peaks"])
    columns = list(zip(*(r["ranks"] for r in rows), strict=True))
    return dict(
        updates=len(rows),
        physical_calls=[list(group[-1]["physical_calls"]) if group[-1].get("physical_calls") else None
                        for group in columns],
        profiles=[dict(**costs(ranks), **bandwidth(ranks)) for ranks in columns],
        peak=[median(row["peaks"][i] for row in rows) for i in range(rank_count)],
        high=[sum(row["warnings"][i] for row in rows) for i in range(rank_count)],
        latest=max(range(rank_count), key=lambda i: median(row["arrivals"][i] for row in rows)),
        arrivals=[median(row["arrivals"][i] for row in rows) for i in range(rank_count)],
        coordinator_wait=median(row["coordinator_wait"] for row in rows),
        arrival_gap=median(row["arrival_gap"] for row in rows),
        transfer=[median(row["transfer"][i] for row in rows) for i in range(rank_count)],
        step_seconds=median(row["step_seconds"] for row in rows),
    )


class Balance:
    def __init__(self, settings, target, shards, micros, *, qualified=None):
        self.window = settings["window"]
        self.frequency = settings["excess_updates"]
        self.duration = settings["excess_seconds"]
        # Keep at least five percentage points between warning and hard stop.
        self.line = min(.75, target + .05)
        self.recovery_line = self.line - settings["recovery_margin"]
        self.shards = list(shards)
        self.micros = list(micros)
        self.qualified = list(micros if qualified is None else qualified)
        if len(self.qualified) != len(micros) or any(type(v) is not int or v < m
                                                     for v,m in zip(self.qualified, micros)):
            raise ValueError("Invalid per-rank microbatch bounds")
        self.next_rank = 0
        self.plateaus = {}
        self.target = min(target, self.line)
        self.rows = deque(maxlen=self.window)
        self.high_since = [None] * len(shards)
        self.recovering = set()
        self.trial = None
        self.rejected = set()
        self.last_samples = [float("-inf")] * len(shards)

    def _can_add(self, i, count):
        """Check both margins on the receiving rank over the entire window."""
        if i in self.recovering or any(r["warnings"][i] or r["ranks"][i].get("thermal") != "nominal"
                                       for r in self.rows):
            return False
        required = count * max(r["cost"][i] for r in self.rows)
        return required > 0 and min(r["room"][i] for r in self.rows) > required

    def _try_plan(self, donor, before, reason):
        shards, micros = self.shards.copy(), self.micros.copy()
        options = []
        moved = min(shards[donor] - 1, max(1, shards[donor] // 16))
        available = [i for i, peak in enumerate(before["peak"]) if i != donor
                     and peak < self.recovery_line and self._can_add(i, moved)]
        if available:
            peer = min(available, key=before["arrivals"].__getitem__)
            shifted = shards.copy()
            shifted[donor] -= moved
            shifted[peer] += moved
            options.append((shifted, [min(m, s) for m, s in zip(micros, shifted)]))
        if reason == "memory" and micros[donor] > 1:
            smaller = micros.copy()
            smaller[donor] -= max(1, micros[donor] // 8)
            options.append((shards, smaller))
        for proposed, physical in options:
            key = tuple(proposed), tuple(physical)
            if key not in self.rejected:
                self.trial = dict(shards=shards, microbatches=micros, before=before, donor=donor, reason=reason)
                self.shards, self.micros = proposed, physical
                self.rows.clear()
                return dict(action="trial", **self.trial, next_shards=proposed, next_microbatches=physical)
        return None

    def _restore(self, before):
        # Serialize the comparisons, never the ceilings. A plateau belongs
        # to the measured rank and shard, not to its peers' vector of sizes.
        if any(r["os_warning"] for r in self.rows):
            return None
        for offset in range(len(self.micros)):
            i = (self.next_rank + offset) % len(self.micros)
            size = self.micros[i]
            limit = self.plateaus.get((i, self.shards[i]), self.qualified[i])
            if size >= min(self.shards[i], self.qualified[i], limit) or not self._can_add(i, 1):
                continue
            larger = self.micros.copy()
            larger[i] += 1
            if (tuple(self.shards), tuple(larger)) in self.rejected:
                continue
            self.trial = dict(shards=self.shards.copy(), microbatches=self.micros.copy(),
                              before=before, donor=i, reason="restore")
            self.next_rank = (i + 1) % len(self.micros)
            self.micros = larger
            self.rows.clear()
            return dict(action="trial", **self.trial, next_shards=self.shards, next_microbatches=larger)
        return None

    def _finish_trial(self, after, *, unsafe=False):
        trial = self.trial
        before, donor, reason = trial["before"], trial["donor"], trial["reason"]
        pressure_moved = any(new > old and new >= self.frequency for i, (new, old) in
                             enumerate(zip(after["high"], before["high"])) if i != donor or reason != "memory")
        if reason == "memory":
            improved = (after["high"][donor] < before["high"][donor]
                        or after["peak"][donor] < before["peak"][donor] - .005)
        elif reason == "restore":
            faster = after["step_seconds"] < .99 * before["step_seconds"]
            closer = (after["arrival_gap"] < .95 * before["arrival_gap"]
                      and after["step_seconds"] <= 1.01 * before["step_seconds"])
            improved = closer or (faster and after["arrival_gap"] <= before["arrival_gap"])
            # An unrelated soft occupancy warning is handled on its own rank.
            pressure_moved = False
            if not improved and not unsafe:
                self.plateaus[donor, self.shards[donor]] = trial["microbatches"][donor]
        else:
            # A zero controller wait can still mean a peer finished far too early.
            improved = (after["arrival_gap"] < .95 * before["arrival_gap"]
                        and after["step_seconds"] <= 1.01 * before["step_seconds"])
        reasons = []
        if unsafe:
            reasons.append("unsafe_growth")
        if pressure_moved:
            reasons.append("pressure_shifted")
        if not improved and not unsafe:
            if reason == "memory":
                reasons.append("no_pressure_relief")
            elif reason == "restore":
                reasons.append("no_restore_gain")
            else:
                if after["arrival_gap"] >= .95 * before["arrival_gap"]:
                    reasons.append("arrival_gap_gain_below_gate")
                if after["step_seconds"] > 1.01 * before["step_seconds"]:
                    reasons.append("step_time_regression")
        tested_shards, tested_micro = self.shards, self.micros
        if improved and not pressure_moved and not unsafe:
            action = "accept"
            self.rejected.clear()
        else:
            action = "rollback"
            if reason != "restore":
                self.rejected.add((tuple(self.shards), tuple(self.micros)))
            self.shards, self.micros = trial["shards"], trial["microbatches"]
        self.rows.clear()
        self.trial = None
        reassess = ("fresh_safe_window" if action == "accept" else
                    "rank_plateau_or_safety_recheck" if reason == "restore" else
                    "different_layout_or_new_qualification")
        return dict(action=action, **trial, after=after, next_shards=self.shards, next_microbatches=self.micros,
                    tested_shards=tested_shards, tested_microbatches=tested_micro,
                    decision_reasons=reasons or ["accepted"], reassess=reassess)

    def observe(self, row, *, allow_change):
        # Compare each rank with its own clock before adding any evidence.
        if len(row["ranks"]) != len(self.shards):
            raise RuntimeError("Incomplete balance telemetry")
        stamps, room, cost = [], [], []
        os_warning = False
        for index, rank in enumerate(row["ranks"]):
            capture = [rank["memory"], *rank["samples"]]
            os_warning |= any(r["pressure"] == 2 for r in capture)
            if any(r["pressure"] not in (1, 2) or not math.isfinite(r["at"]) or r["at"] <= self.last_samples[index]
                   or not .20 < r["physical_free_fraction"] <= 1 for r in capture):
                raise RuntimeError(f"Stale or unsafe balance telemetry on rank {index}")
            stamps.append(max(r["at"] for r in capture))
            # Use a conservative upper estimate including the replica's fixed allocation.
            live = rank["memory"]
            driver, tensors = device_peaks(rank)
            budget = live.get("allocator_budget_bytes")
            total = live.get("physical_bytes")
            processes = [r["process_bytes"] for r in capture if "process_bytes" in r]
            if any(type(v) is not int or v <= 0 for v in (budget, total, driver, live.get("process_bytes"), *processes)):
                cost.append(0)
                room.append(0)
                continue
            cost.append(max(driver, tensors or 0, *processes) / self.micros[index])
            minimum = min(r["physical_free_fraction"] for r in capture)
            physical = total * (minimum - (1 - self.target))
            room.append(min(physical, budget - driver))
        peaks, warnings, durations = readings(row, self.line, self.high_since)
        self.last_samples = stamps
        self.rows.append(dict(
            peaks=peaks, warnings=warnings, room=room, cost=cost, os_warning=os_warning,
            ranks=row["ranks"],
            arrivals=[rank["gradient_delivery_s"] for rank in row["ranks"]],
            coordinator_wait=row["sync_wait_s"], arrival_gap=row["delivery_spread_s"],
            transfer=[rank.get("weight_send_s", 0.) + rank.get("gradient_return_s", 0.) for rank in row["ranks"]],
            step_seconds=row["step_s"],
        ))
        hot, events = [], []
        for i, (peak, warning, elapsed) in enumerate(zip(peaks, warnings, durations)):
            frequency = sum(item["warnings"][i] for item in self.rows)
            if warning:
                events.append(dict(action="pressure_observed", rank=i, peak=peak, sustained_seconds=elapsed,
                                   recent_updates=frequency, window=self.window, line=self.line))
            if warning and (elapsed >= self.duration or frequency >= self.frequency):
                self.recovering.add(i)
                hot.append(i)
            if frequency == 0 and peak < self.recovery_line:
                if i in self.recovering:
                    events.append(dict(action="pressure_recovered", rank=i, peak=peak))
                self.recovering.discard(i)
        if self.trial:
            growing = [i for i in range(len(self.shards)) if self.shards[i] > self.trial["shards"][i]
                       or self.micros[i] > self.trial["microbatches"][i]]
            if ((self.trial["reason"] == "restore" and os_warning)
                    or any(warnings[i] or room[i] <= 0 or row["ranks"][i].get("thermal") != "nominal"
                           for i in growing)):
                return [*events, self._finish_trial(summarize(self.rows), unsafe=True)]
        if len(self.rows) < self.window:
            return events
        before = summarize(self.rows)
        if self.trial:
            return [*events, self._finish_trial(before)]
        if not allow_change:
            return events
        change = None
        if hot:
            for i in sorted(hot, key=peaks.__getitem__, reverse=True):
                change = self._try_plan(i, before, "memory")
                if change:
                    break
        elif (not self.recovering and not any(before["high"])
              and max(before["coordinator_wait"], before["arrival_gap"]) > max(.05, before["step_seconds"] * .08)):
            change = self._try_plan(before["latest"], before, "wait")
        if not change:
            change = self._restore(before)
        return [*events, change] if change else events


def decision_text(event):
    fields = [f"balance={event['action']}"]
    for key in ("reason", "rank", "donor", "tested_shards", "tested_microbatches", "next_shards",
                "next_microbatches", "decision_reasons", "reassess"):
        if key in event:
            fields.append(f"{key}={event[key]}")
    for key in ("before", "after"):
        if key in event:
            view = event[key]
            rate = sum(event["shards"]) / view["step_seconds"]
            fields.append(f"{key}(median_step_images_s={rate:.2f} wait_s={view['coordinator_wait']:.3f} "
                          f"full_gap_s={view['arrival_gap']:.3f} calls={view['physical_calls']})")
    return " ".join(fields)
