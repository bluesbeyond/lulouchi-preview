"""Summarize recorded rank work and coordinator waits without loading a model.

Run python -m lulouchi.misc.contribution RUN_OR_DB. All timing summaries are
in milliseconds. A positive signed gap means the worker replied later. A
native logical call can be one of several forwards in an optimizer update.
Row shares measure assigned work only. No speedup can be inferred here.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

from ..monitoring.metrics_log import readonly_connection


def _positive(n):
    return type(n) is int and n > 0


def _seconds(t):
    return type(t) in (int, float) and math.isfinite(t) and t >= 0


def _stats(seconds):
    observed = sorted(t * 1000 for t in seconds if t is not None)
    complete = bool(observed) and len(observed) == len(seconds)
    return dict(expected=len(seconds), observed=len(observed),
                median=median(observed) if complete else None,
                p95=observed[math.ceil(.95 * len(observed)) - 1] if complete else None)


def _gaps(values):
    signed = _stats(values)
    absolute = _stats([abs(v) if v is not None else None for v in values])
    return dict(worker_minus_local_ms=signed, absolute_gap_ms=absolute,
                worker_later=sum(v is not None and v > 0 for v in values),
                local_later=sum(v is not None and v < 0 for v in values))


def _sum(values):
    return sum(values) if values and None not in values else None


def _phase(data, phase, n):
    timing = data.get("timings") or {}
    if not isinstance(timing, dict):
        timing = {}
    ready = timing.get(phase + "_ready_s")
    if not isinstance(ready, list) or len(ready) != n:
        ready = [None] * n
    join = timing.get(phase + "_join_s")
    return ready, join if _seconds(join) else None


def _workers(data, n):
    layouts = data.get("layouts")
    values = layouts.get("workers") if isinstance(layouts, dict) else None
    if (isinstance(values, list) and len(values) == n - 1 and
            all(isinstance(w, dict) and w.get("rank") == i for i, w in enumerate(values, 1))):
        return values
    return [{} for _ in range(n - 1)]


def _captured(replay, chunks):
    return (isinstance(replay, dict) and replay.get("captured") == chunks
            and all(_positive(n) for group in replay["captured"] for n in group))


def _forward(row):
    calls = row.get("calls")
    if not _positive(row.get("logical_batch")) or not isinstance(calls, list):
        return None
    offset, result = 0, []
    for call in calls:
        if not isinstance(call, dict) or type(call.get("start")) is not int or call["start"] != offset:
            return None
        sizes = call.get("sizes")
        if not isinstance(sizes, list) or not sizes or not all(map(_positive, sizes)):
            return None
        tickets = [w.get("ticket", "unknown") for w in _workers(call, len(sizes))]
        chunks = call.get("physical_calls", [[size] for size in sizes])
        if (not isinstance(chunks, list) or len(chunks) != len(sizes)
                or any(not isinstance(parts, list) or not all(map(_positive, parts)) or sum(parts) != size
                       for parts, size in zip(chunks, sizes))):
            return None
        # Forward recomputation counters are placeholders until backward returns.
        marked = None
        if "replay" in call:
            marked = "physical_calls" in call and _captured(call["replay"], chunks)
        result.append((sizes, tickets, _phase(call, "forward", len(sizes)), chunks, marked))
        offset += sum(sizes)
    return result if offset == row["logical_batch"] else None


def _backward(row, tickets):
    n = len(tickets) + 1
    ready, join = _phase(row, "backward", n)
    timing = row.get("timings")
    if not timing:
        # Layout-only traces record a returned seed layout for each live ticket.
        receipts = [bool(_positive(ticket) and w.get("ticket") == ticket and w.get("gradient_seeds") is not None)
                    for ticket, w in zip(tickets, _workers(row, n))]
    else:
        frames = timing.get("backward_rpc") if isinstance(timing, dict) else None
        receipts = [bool(isinstance(frames, list) and len(frames) == n - 1
                         and isinstance(frames[i], dict) and _positive(frames[i].get("received_bytes"))
                         and _seconds(ready[i+1])) for i in range(n-1)]
    for index, ticket in enumerate(tickets):
        if ticket is not None and not receipts[index]:
            ready[index + 1] = join = None
    return receipts, (ready, join), row.get("replay")


class _Rank:
    def __init__(self):
        self.rows = self.calls = 0
        self.receipts = Counter()
        self.gaps = defaultdict(list)
        self.logical_gaps = []
        self.replay = Counter()
        self.recomputed_calls = self.recomputed_rows = 0

    def recomputation(self, rank, chunks, marked, record, replay):
        if marked is None and replay is None:
            return
        if record is None:
            self.replay["missing"] += 1
            return
        parts = replay.get("recomputed") if marked and _captured(replay, chunks) else None
        if (not isinstance(parts, list) or len(parts) != len(chunks)
                or not isinstance(parts[rank], list) or len(parts[rank]) != len(chunks[rank])
                or any(type(n) is not int or n not in (0, size)
                       for n, size in zip(parts[rank], chunks[rank]))):
            self.replay["incomplete"] += 1
            return
        self.replay["verified"] += 1
        self.recomputed_calls += sum(n > 0 for n in parts[rank])
        self.recomputed_rows += sum(parts[rank])

    def arrival(self, phase, ready, rank):
        delta = ready[rank] - ready[0] if _seconds(ready[0]) and _seconds(ready[rank]) else None
        self.gaps[phase].append(delta)
        return abs(delta) if delta is not None else None

    def summary(self, rank, total):
        row = dict(rank=rank, rows=self.rows, row_share=self.rows / total, physical_calls=self.calls)
        row.update({phase: _gaps(v) for phase, v in self.gaps.items()})
        if self.replay:
            complete = not (self.replay["missing"] or self.replay["incomplete"])
            row["replay"] = {k: self.replay[k] for k in ("verified", "missing", "incomplete")}
            row["recomputed_calls"] = self.recomputed_calls if complete else None
            row["recomputed_rows"] = self.recomputed_rows if complete else None
        if self.receipts:
            row["worker_backward"] = {k: self.receipts[k] for k in ("verified", "missing", "incomplete", "no_ticket")}
            row["absolute_gap_ms_per_logical_call"] = _stats(self.logical_gaps)
        return row


def _work(ranks):
    total = sum(r.rows for r in ranks.values())
    return dict(rows=total or None, ranks=[r.summary(i, total) for i, r in sorted(ranks.items())])


def _native(forwards, backwards, invalid, unmatched, duplicates):
    if not forwards and not invalid and not unmatched:
        return None
    ranks = defaultdict(_Rank)
    joins = {"forward": [], "backward": []}
    logical = []
    waves = 0
    for key, calls in forwards.items():
        gaps, blocking = defaultdict(list), []
        for index, (sizes, tickets, forward, chunks, marked) in enumerate(calls):
            waves += 1
            record = backwards.get((key, index))
            receipts, backward, replay = record or ([], ([None] * len(sizes), None), None)
            active = [ticket is not None for ticket in tickets]
            for phase, (_, join) in (("forward", forward), ("backward", backward)):
                if len(sizes) > 1 and (phase == "forward" or any(active)):
                    joins[phase].append(join)
                    blocking.append(join)
            for i, size in enumerate(sizes):
                rank = ranks[i]
                rank.rows += size
                rank.calls += len(chunks[i])
                rank.recomputation(i, chunks, marked, record, replay)
                if not i:
                    continue
                gaps[i].append(rank.arrival("forward", forward[0], i))
                if not active[i-1]:
                    rank.receipts["no_ticket"] += 1
                    continue
                if record is None:
                    rank.receipts["missing"] += 1
                elif not record or not receipts[i-1]:
                    rank.receipts["incomplete"] += 1
                else:
                    rank.receipts["verified"] += 1
                gaps[i].append(rank.arrival("backward", backward[0], i))
        if blocking:
            logical.append(_sum(blocking))
        for i, values in gaps.items():
            ranks[i].logical_gaps.append(_sum(values))
    return dict(**_work(ranks), logical_calls=len(forwards), physical_calls=waves,
                invalid_forwards=invalid, unmatched_backwards=unmatched, duplicate_backwards=duplicates,
                forward_join_ms=_stats(joins["forward"]), backward_join_ms=_stats(joins["backward"]),
                join_ms_per_logical_call=_stats(logical))


def report(path):
    """Read a consistent SQLite snapshot. Only aggregate numeric receipts leave this function."""
    path = Path(path)
    if path.is_dir():
        path = path / "training.sqlite3"
    forwards, backwards = {}, {}
    ranks, balance = defaultdict(_Rank), Counter()
    joins, spreads = [], []
    ambiguous = set()
    session = invalid = unmatched = duplicates = invalid_steps = unreadable = 0
    with closing(readonly_connection(path)) as db:
        for stream, payload in db.execute(
                "SELECT stream,payload FROM records WHERE stream IN "
                "('setup','pool-forward','pool-backward','steps','balance') ORDER BY id"):
            if stream == "setup":
                session += 1  # Call IDs restart when a pool opens.
                continue
            try:
                row = json.loads(payload)
                if not isinstance(row, dict):
                    raise ValueError
            except (ValueError, TypeError):
                unreadable += 1
                continue
            if stream == "balance":
                if row.get("action") in ("trial", "accept", "rollback"):
                    balance[row["action"]] += 1
            elif stream == "steps":
                if row.get("phase") in ("discarded", "probe"):
                    continue
                parts = row.get("ranks")
                if parts is None and "shards" not in row:
                    continue  # Ordinary user record_step(), without rank receipts.
                if (not isinstance(parts, list) or not parts or
                        not all(isinstance(r, dict) and _positive(r.get("count")) for r in parts) or
                        [r["count"] for r in parts] != row.get("shards")):
                    invalid_steps += 1
                    continue
                delivery = [r.get("gradient_delivery_s") for r in parts]
                spreads.append(max(delivery) - min(delivery) if all(map(_seconds, delivery)) else None)
                wait = row.get("sync_wait_s")
                joins.append(wait if _seconds(wait) else None)
                for i, part in enumerate(parts):
                    rank = ranks[i]
                    rank.rows += part["count"]
                    calls = part.get("physical_calls")
                    if (isinstance(calls, list) and all(map(_positive, calls)) and sum(calls) == part["count"]
                            and rank.calls is not None):
                        rank.calls += len(calls)
                    else:
                        rank.calls = None
                    if i:
                        rank.arrival("delivery", delivery, i)
            elif stream == "pool-forward":
                key = session, row.get("id")
                calls = _forward(row)
                if not _positive(key[1]) or key in ambiguous:
                    invalid += 1
                elif key in forwards or not calls:
                    # Concurrent pools can reuse an ID. Do not attribute either call.
                    invalid += 1 + int(key in forwards)
                    forwards.pop(key, None)
                    ambiguous.add(key)
                else:
                    forwards[key] = calls
            else:
                key, index = (session, row.get("id")), row.get("index")
                if (not _positive(key[1]) or type(index) is not int or
                        not 0 <= index < len(forwards.get(key, ()))):
                    unmatched += 1
                elif (key, index) in backwards:
                    duplicates += 1
                    backwards[key, index] = False
                else:
                    backwards[key, index] = _backward(row, forwards[key][index][1])
    prepared = None
    if joins or invalid_steps or balance:
        prepared = dict(**_work(ranks), steps=len(joins), invalid_steps=invalid_steps,
                        delivery_spread_ms=_stats(spreads), join_ms=_stats(joins),
                        balance={k: balance[k] for k in ("trial", "accept", "rollback")})
    return dict(native=_native(forwards, backwards, invalid, unmatched, duplicates),
                prepared=prepared, unreadable_records=unreadable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("RUN_OR_DB")
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.RUN_OR_DB), indent=2, allow_nan=False))
    except (OSError, sqlite3.Error, ValueError, OverflowError):
        print(json.dumps({"error": "Cannot read a Lulouchi training log"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
