"""Process-local MPS cache management for node-local training."""

import gc
import time


POLICIES = ("balanced", "benchmark", "pressure")


def validate_policy(name):
    if name not in POLICIES:
        raise ValueError("training.mps_cleanup must be balanced, benchmark or pressure")
    return name


def snapshot():
    import torch
    from .train_memory import counters

    vm = counters().read()
    return dict(tensor_bytes=torch.mps.current_allocated_memory(),
                driver_bytes=torch.mps.driver_allocated_memory(),
                physical_free_bytes=vm["physical_free_bytes"],
                pressure=vm["pressure"], swapouts=vm["vm_pages"]["Swapouts"],
                swapins=vm["vm_pages"].get("Swapins"),
                **{k: vm.get(k) for k in ("inactive_bytes","file_backed_bytes","compressed_bytes",
                                            "speculative_bytes","wired_bytes","active_bytes")})


class MPSCleanup:
    """One instance per replica. Only the owner decides when gradients can be discarded."""

    def __init__(self, policy, physical_target):
        self.policy = validate_policy(policy)
        self.target = physical_target
        self.early_trim_armed = True
        self.gc_armed = True

    def release(self, reason, *, collect=False, vm=None):
        import torch

        started = time.perf_counter()
        torch.mps.synchronize()
        before = snapshot()
        if reason in ("approaching_target", "physical_target") and self.gc_armed:
            collect = True
            self.gc_armed = False
        reclaimed = gc.collect() if collect else 0
        torch.mps.empty_cache()
        after = snapshot()
        return dict(reason=reason, policy=self.policy, before=before, after=after,
                    trigger_occupancy=None if vm is None else 1 - vm["physical_free_fraction"],
                    collected_python=collect, python_objects=reclaimed, elapsed_s=time.perf_counter() - started)

    def before_microbatch(self, vm):
        if self.target is None:
            return None
        occupied = 1 - vm["physical_free_fraction"]
        if occupied < self.target - .05:
            self.gc_armed = True
        if occupied > self.target:
            self.early_trim_armed = False
            return self.release("physical_target", vm=vm)
        if self.policy == "pressure":
            # Trim once on approach, then wait for headroom to recover before rearming.
            if occupied < self.target - .05:
                self.early_trim_armed = True
            elif self.early_trim_armed and occupied >= self.target - .03:
                self.early_trim_armed = False
                return self.release("approaching_target", vm=vm)
        return None

    def boundary(self, reason):
        self.early_trim_armed = True
        if reason == "probe_window" or self.policy == "benchmark":
            return self.release(reason, collect=self.policy == "benchmark")
        return None


def record_job_finish(group, store, *, timed_out):
    """Record release separately once training or probe selection has been published."""
    if timed_out:
        receipt = dict(status="skipped_after_probe_timeout")
    else:
        try:
            receipt = dict(status="complete", ranks=group.finish_benchmark())
        except Exception as exc:
            receipt = dict(status="failed", error=type(exc).__name__)
    store.append("mps-cleanup", dict(reason="finished", **receipt))
