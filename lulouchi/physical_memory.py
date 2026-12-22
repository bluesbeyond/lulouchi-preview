"""Per-rank feedback for a native PyTorch training loop. No background sampling."""
from collections import deque
import math
import time


class Window:
    def __init__(self, window=5, hits=3, seconds=3.):
        self.recent = deque(maxlen=window)
        self.hits, self.seconds = hits, seconds
        self.since = None

    def sample(self, high, now):
        self.recent.append(high)
        if not high:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return sum(self.recent) >= self.hits or now - self.since >= self.seconds


class PhysicalMemory:
    """One monitor per pool. Decisions are independent and latched until acknowledged."""

    def __init__(self, pool, target, stop_free=.20, window=5, hits=3, seconds=3., recovery_steps=5, max_age=3.):
        if (not 0 < target < 1 - stop_free < 1 or not math.isfinite(seconds) or seconds <= 0
                or not math.isfinite(max_age) or max_age <= 0
                or any(type(v) is not int for v in (window, hits, recovery_steps))
                or not 1 <= hits <= window or recovery_steps < 1):
            raise ValueError("Invalid physical memory policy")
        self.pool, self.target, self.stop_free = pool, target, stop_free
        self.hosts = tuple(node['host'] for node in pool.nodes)
        if not self.hosts or len(set(self.hosts)) != len(self.hosts):
            raise ValueError("Expected distinct hosts")
        self.settings = (window, hits, seconds)
        self.recovery_steps = recovery_steps
        self.windows, self.low, self.history, self.baseline = {}, {}, {}, {}
        self.pending, self.frozen = set(), set()
        self.triggers = {}
        for host in self.hosts:
            self.acknowledge(host)
        self.frozen.clear()
        self.restore = {h: [] for h in self.hosts}
        self.latest = {}
        self.last_observed_at = None
        self.timestamps = {}
        self.max_age = max_age
        self.expiry = None
        self.invalidated = False
        self.last_adjustment = None

    def acknowledge(self, host):
        """Reset just one rank after the caller changes its work at a safe boundary."""
        if host not in self.hosts:
            raise KeyError(host)
        self.pending.discard(host)
        self.frozen.add(host)
        self.windows[host] = Window(*self.settings)
        self.low[host] = None
        self.history[host] = deque(maxlen=self.recovery_steps)

    def _invalidate(self):
        # A gap breaks every recovery streak. Keep pending decreases latched.
        self.latest.clear()
        self.frozen.update(self.hosts)
        for host in self.hosts:
            self.history[host].clear()
            self.low[host] = None
            self.windows[host] = Window(*self.settings)

    def sample(self, *, step_complete=False, release_cache=False, collect_garbage=False):
        start = time.monotonic()
        try:
            rows = self.pool.memory_stats(physical_target=self.target, stop_free=self.stop_free,
                                          include_thermal=True, release_cache=release_cache,
                                          collect_garbage=collect_garbage)
            now = time.monotonic()
            if not 0 <= now - start <= self.max_age:
                raise RuntimeError("Physical memory telemetry arrived too late")
        except BaseException:
            self._invalidate()
            raise
        # Live replies carry the request's coordinator-side monotonic timestamp.
        # Direct observations (including historical rows) always use wall age.
        return self._observe(rows, now, step_complete, live_start=start)

    def _validate(self, rows, now, ages):
        if not math.isfinite(now) or (self.last_observed_at is not None and now <= self.last_observed_at):
            raise RuntimeError("Stale physical memory sample")
        if self.invalidated:
            raise RuntimeError("Boot, memory capacity or swap changed; requalify the pool")
        if tuple(r["host"] for r in rows) != self.hosts:
            raise RuntimeError("Missing or reordered physical memory samples")
        identities = {}
        for r, age in zip(rows, ages, strict=True):
            host, stamp = r["host"], r["at"]
            if (not math.isfinite(stamp) or not 0 <= age <= self.max_age
                    or stamp <= self.timestamps.get(host, 0)):
                raise RuntimeError(f"Stale physical memory sample on {host}")
            boot = r["boot_id"]
            swaps = (r["vm_pages"]["Swapins"], r["vm_pages"]["Swapouts"])
            if not isinstance(boot, str) or not boot.strip() or any(type(v) is not int or v < 0 for v in swaps):
                raise RuntimeError(f"Invalid boot or swap counters on {host}")
            total, free = r["physical_bytes"], r["physical_free_bytes"]
            identity = total, boot, swaps
            if self.baseline.get(host, identity) != identity:
                self.invalidated = True
                raise RuntimeError(f"Memory capacity, swap or boot changed on {host}")
            identities[host] = identity
            if (any(type(v) is not int or v < 0 for v in (total, free, r["driver_bytes"],
                    r["tensor_bytes"], r["process_bytes"], r["allocator_budget_bytes"]))
                    or not 0 < free <= total or not abs(r["physical_free_fraction"] - free / total) < 1e-8
                    or r["driver_bytes"] >= r["allocator_budget_bytes"]):
                raise RuntimeError(f"Inconsistent physical memory telemetry on {host}")
            if free / total <= self.stop_free or r["pressure"] != 1 or r["thermal"] not in ("nominal", "fair"):
                raise RuntimeError(f"Free floor, pressure or thermal guard on {host}")
            if r["physical_margin_bytes"] != int(self.target * total) - (total - free):
                raise RuntimeError(f"Physical memory target mismatch on {host}")
            if "pending_driver_bytes" not in r and host in self.latest:
                # Older observation sources have no allocator-side receipt.
                from .train_memory import pending_driver
                r["pending_driver_bytes"] = pending_driver(r, self.latest[host])
            pending = r.get("pending_driver_bytes", 0)
            if (type(pending) is not int or not 0 <= pending <= r["driver_bytes"]
                    or free - pending <= self.stop_free * total):
                raise RuntimeError(f"Unsafe pending driver allocation on {host}")
        return identities

    def observe(self, rows, now, *, step_complete=False):
        """Validate one complete round before counting any host's observations."""
        return self._observe(rows, now, step_complete)

    def _observe(self, rows, now, step_complete, live_start=None):
        try:
            if live_start is not None and rows and "poll_id" in rows[0]:
                poll = rows[0]["poll_id"]
                if (type(poll) is not int or not live_start <= poll / 1e9 <= now
                        or any(r.get("poll_id") != poll for r in rows)):
                    raise RuntimeError("Stale or mismatched memory poll")
                ages = [now - live_start] * len(rows)
            else:
                wall = time.time()
                ages = [wall - r["at"] for r in rows]
            identities = self._validate(rows, now, ages)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            self._invalidate()
            raise RuntimeError("Incomplete physical memory telemetry") from error
        except RuntimeError:
            self._invalidate()
            raise
        if self.last_observed_at is not None and now - self.last_observed_at > self.max_age:
            self._invalidate()
        self.timestamps = {r["host"]: r["at"] for r in rows}
        self.expiry = time.monotonic() + self.max_age - max(ages)
        self.baseline.update(identities)
        self.last_observed_at = now
        for r, age in zip(rows, ages, strict=True):
            host = r['host']
            margin = r["physical_margin_bytes"] - r.get("pending_driver_bytes", 0)
            r["planning_margin_bytes"] = margin
            if self.windows[host].sample(margin <= 0, now) and host not in self.pending:
                self.pending.add(host)
                self.triggers[host] = ("repeated_target_crossing" if
                    sum(self.windows[host].recent) >= self.settings[1] else "sustained_target_crossing")
            if margin <= 0 or r['thermal'] != 'nominal':
                self.frozen.add(host)
                self.history[host].clear()
                margin = min(0, margin)
            low = self.low[host]
            self.low[host] = margin if low is None else min(low, margin)
            history = self.history[host]
            if step_complete:
                history.append(self.low[host])
                self.low[host] = None
            recovered = len(history) == self.recovery_steps and min(history) > 0
            if recovered and host not in self.pending:
                self.frozen.discard(host)
            action = 'lower' if host in self.pending else 'hold' if host in self.frozen else 'stable'
            reason = (self.triggers[host] if host in self.pending else
                      'thermal_fair' if r['thermal'] == 'fair' else
                      'target_crossing' if r['physical_margin_bytes'] <= 0 else
                      'pending_driver_growth' if r['planning_margin_bytes'] <= 0 else
                      'awaiting_clean_updates' if host in self.frozen else 'within_policy')
            r.update(sample_age_s=age, memory_action=action, memory_action_reason=reason, recovery_margin_bytes=(
                min(min(history), margin) if recovered and action == 'stable' else 0))
        self.latest = {r['host']: dict(r) for r in rows}
        return rows

    def bind(self, optimizer, *, item_bytes=None):
        """Check this pool at startup and after optimizer steps. Return a removable hook.

        Only previously reduced widths can be restored. Pass measured per-rank
        item costs for restoration. Without them the hook only backs off.
        """
        pool = self.pool
        widths = getattr(pool, "rank_microbatches", None)
        if widths is None:
            raise ValueError("Set cluster.rank_microbatches before binding a memory monitor")
        if item_bytes is not None:
            item_bytes = tuple(item_bytes)
            if len(item_bytes) != len(widths) or any(
                    type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in item_bytes):
                raise ValueError("Expected a positive measured item cost per rank")
        members = {id(p) for p in pool.parameters()}
        if not any(id(q) in members for g in optimizer.param_groups for q in g["params"]):
            raise ValueError("Optimizer does not update this pool")
        self.sample()

        def completed(opt, args, kwargs):
            nonlocal widths
            if pool.rank_microbatches != widths:
                raise RuntimeError("Rank widths changed outside the bound memory policy")
            rows = self.sample(step_complete=True)
            # With no measured cost the limit can only decrease.
            costs = item_bytes or [max(r["process_bytes"], r["driver_bytes"]) for r in rows]
            next_widths = self.adjust(widths, item_bytes=costs, allow_restore=item_bytes is not None)
            self.last_adjustment = dict(previous=list(widths), current=next_widths,
                                        reasons=[r["memory_action_reason"] for r in rows])
            if list(widths) != next_widths:
                pool.set_rank_microbatches(next_widths)
                widths = pool.rank_microbatches
                if getattr(pool, "_trace", None) is not None:
                    pool._trace.append("pool-memory", self.last_adjustment)

        return optimizer.register_step_post_hook(completed)

    def adjust(self, counts, *, item_bytes, allow_restore=True):
        """At a logical update boundary, return new per-rank limits in pool order.

        The cost of one additional item comes from the workload's measured peaks.
        Restoration is limited to a previously reduced size, one item per window.
        A caller must restart at a safe boundary if even one item cannot fit.
        """
        if self.latest and time.monotonic() > self.expiry:
            self._invalidate()
        if not self.latest or len(counts) != len(self.hosts) or len(item_bytes) != len(counts):
            raise ValueError("Sample every rank before adjusting physical limits")
        if any(type(v) is not int or v < 1 for v in counts):
            raise ValueError("Expected positive per-rank counts")
        if any(not math.isfinite(v) or v <= 0 for v in item_bytes):
            raise ValueError("Expected positive, finite per-item costs")
        if any(host in self.pending and n == 1 for host, n in zip(self.hosts, counts)):
            raise MemoryError("A participating Mac cannot reduce its microbatch further")
        result = list(counts)
        for i, host in enumerate(self.hosts):
            row = self.latest[host]
            stack = self.restore[host]
            if host in self.pending:
                stack.append((counts[i], item_bytes[i], row['driver_bytes'], row['process_bytes']))
                result[i] -= 1
            elif allow_restore and stack and host not in self.frozen:
                old, cost, driver, process = stack[-1]
                required = max(cost, item_bytes[i], driver-row['driver_bytes'], process-row['process_bytes'])
                if (counts[i]+1 != old or row['recovery_margin_bytes'] <= required
                        or row['allocator_budget_bytes']-row['driver_bytes'] <= required):
                    continue
                result[i] += 1
                stack.pop()
            else:
                continue
            self.acknowledge(host)
        return result
