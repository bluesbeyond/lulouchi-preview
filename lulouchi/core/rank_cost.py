"""Rank-local resource costs. Keep device counters and wire traffic separate."""
from math import isfinite
from statistics import mean


def number(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def device_peaks(rank):
    readings = [rank.get("memory", {}), *rank.get("samples", [])]

    def peak(key):
        values = [rank.get("peak_" + key), *(r.get(key) for r in readings)]
        return max((v for v in values if number(v)), default=None)

    return peak("driver_bytes"), peak("tensor_bytes")


def bandwidth(steps):
    """Per-step counter differences, measured on the computing Mac's own clock."""
    samples = [s.get("bandwidth") for s in steps]
    if not samples or not all(isinstance(s, dict) and number(s.get("duration_s"))
                              and s["duration_s"] > 0 for s in samples):
        return {}
    elapsed = sum(s["duration_s"] for s in samples)
    if all(type(s.get("dram_bytes")) is int and s["dram_bytes"] >= 0 and
           "dram_high_residency" not in s for s in samples):
        count = sum(s["count"] for s in steps)
        total = sum(s["dram_bytes"] for s in samples)
        return dict(dram_bytes_per_image=total / count, dram_bytes_s=total / elapsed)
    if all(number(s.get("dram_high_residency")) and s["dram_high_residency"] <= 1
           and "dram_bytes" not in s for s in samples):
        return dict(dram_high_residency=sum(s["dram_high_residency"] * s["duration_s"]
                                            for s in samples) / elapsed)
    return {}


def costs(steps):
    """Summarize observed MPS peaks, allocator use and synchronized compute."""
    pairs = [device_peaks(s) for s in steps]
    budgets = [s.get("memory", {}).get("allocator_budget_bytes") for s in steps]
    drivers, tensors = zip(*pairs)
    used = None
    if None not in drivers and all(number(b) and b for b in budgets):
        used = max(d / b for d, b in zip(drivers, budgets))
    mps = None
    if all(number(s.get("mps_forward_s")) and number(s.get("mps_backward_s"))
           and s.get("count", 0) > 0 for s in steps):
        mps = sum(s["mps_forward_s"] + s["mps_backward_s"] for s in steps) / sum(s["count"] for s in steps)
    busy = [r["gpu_pct"] for step in steps for r in step.get("samples", [])
            if number(r.get("gpu_pct")) and r["gpu_pct"] <= 100]
    return dict(peak_driver_bytes=max(drivers) if None not in drivers else None,
                peak_tensor_bytes=max(tensors) if None not in tensors else None,
                driver_fraction=used, mps_seconds_per_image=mps,
                gpu_busy_pct=mean(busy) if busy else None)


def cost_fields(profiles):
    """Compare only quantities available in the same units on this rank."""
    def common(key):
        return all(number(p.get(key)) for p in profiles)

    memory = next((k for k in ("driver_fraction", "peak_driver_bytes") if common(k)), None)
    traffic = next((k for k in ("dram_bytes_per_image", "dram_high_residency") if common(k)), None)
    return [k for k in (memory, traffic, "mps_seconds_per_image", "peak_bytes") if k and common(k)]
