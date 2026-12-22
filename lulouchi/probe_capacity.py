"""Physical margin and observed trial peaks. No reclaim assumptions."""
import math
import time


def margin(total, free, target, model_bytes=None):
    reserve = max(total // 5 + 1, math.ceil(total * (1 - target)))
    slack = free - reserve
    item = dict(physical_bytes=total, physical_free_bytes=free, reserve_bytes=reserve,
                target_fraction=target, remaining_bytes=slack, remaining_gib=slack / 2**30,
                capacity_confirmed=False)
    if model_bytes is not None:
        item.update(model_and_grad_bytes=model_bytes, estimated_shortfall_bytes=max(0, model_bytes - slack))
    return item


def peak_record(base, reading, target, stage):
    if not reading.get("physical_bytes"):
        return dict(kind="physical_ceiling", stage=stage, target_fraction=target,
                    observed_fraction=1-reading["physical_free_fraction"])
    total = reading["physical_bytes"]
    free = reading.get("physical_free_bytes", round(total * reading["physical_free_fraction"]))
    data = margin(total, free, target)
    base_free = base.get("physical_free_bytes")
    return dict(data, kind="physical_ceiling", stage=stage, at=reading.get("at", time.time()),
                observed_bytes=total-free, limit_bytes=total-data["reserve_bytes"],
                over_bytes=max(0, -data["remaining_bytes"]),
                growth_bytes=None if base_free is None else base_free-free,
                driver_bytes=reading.get("driver_bytes"), tensor_bytes=reading.get("tensor_bytes"))


def reserve_status(nodes):
    """Only the final sampling window can support attempting a measurement."""
    short = [i for i, node in enumerate(nodes)
             if node.get("probe_margin", {}).get("remaining_bytes", 0) < 0]
    measured = nodes and all(node.get("probe_margin") for node in nodes)
    return ("shortfall" if short else "unconfirmed" if measured else "unknown"), short
