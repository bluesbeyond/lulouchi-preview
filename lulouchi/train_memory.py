"""In-process Darwin and MPS counters for a training replica."""
import ctypes
import gc
from functools import lru_cache
import os
import socket
import struct
import time

import torch


class VM(ctypes.Structure):
    # Stable prefix of Darwin vm_statistics64 through HOST_VM_INFO64 revision 1.
    _fields_ = [(k, ctypes.c_uint32) for k in ('free', 'active', 'inactive', 'wired')]
    _fields_ += [(k, ctypes.c_uint64) for k in (
        'zero_fills', 'reactivations', 'pageins', 'pageouts', 'faults', 'cow_faults',
        'lookups', 'hits', 'purges')]
    _fields_ += [(k, ctypes.c_uint32) for k in ('purgeable', 'speculative')]
    _fields_ += [(k, ctypes.c_uint64) for k in ('decompressions', 'compressions', 'swapins', 'swapouts')]
    _fields_ += [(k, ctypes.c_uint32) for k in ('compressor', 'throttled', 'file_backed', 'anonymous')]
    _fields_ += [('uncompressed_in_compressor', ctypes.c_uint64)]


def page_breakdown(vm, page_size, total):
    """Mach free_count includes speculative pages. Match vm_stat's Pages free."""
    free = (vm.free - vm.speculative) * page_size
    if not 0 <= free <= total:
        raise RuntimeError("Invalid Mach free page counters")
    result = dict(physical_free_bytes=free, physical_free_fraction=free / total,
                  physical_occupied_bytes=total - free)
    for label, field in (("active", "active"), ("purgeable", "purgeable"),
                         ("inactive", "inactive"), ("speculative", "speculative"),
                         ("compressed", "compressor"), ("wired", "wired"), ("file_backed", "file_backed")):
        result[label + "_bytes"] = getattr(vm, field) * page_size
        result[label + "_fraction"] = result[label + "_bytes"] / total
    return result


class DarwinCounters:
    def __init__(self):
        self.lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib', use_errno=True)
        self.proc = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
        self.host_port = self.lib.mach_host_self()
        self.name = socket.gethostname()
        self.total = self.sysctl(b'hw.memsize', ctypes.c_uint64)
        self.page_size = os.sysconf('SC_PAGE_SIZE')
        self.boot_id = self.sysctl(b'kern.bootsessionuuid', ctypes.c_char * 64).decode('ascii')

    def sysctl(self, name, kind):
        value = kind()
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if self.lib.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0):
            raise OSError(ctypes.get_errno(), os.fsdecode(name))
        return value.value

    def read(self):
        start = time.perf_counter_ns()
        vm = VM()
        count = ctypes.c_uint(ctypes.sizeof(vm) // 4)
        rc = self.lib.host_statistics64(self.host_port, 4, ctypes.byref(vm), ctypes.byref(count))
        if rc or count.value * 4 < ctypes.sizeof(vm):
            raise RuntimeError(f'host_statistics64 failed ({rc}, {count.value} words)')
        info = ctypes.create_string_buffer(1024)
        if self.proc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)):
            raise OSError(ctypes.get_errno(), 'proc_pid_rusage')
        ru = struct.unpack_from('=35Q', info, 16)
        used = self.total - (vm.free + vm.inactive) * self.page_size
        vm_pages = {label: getattr(vm, key) for label, key in (
            ('Pages occupied by compressor', 'compressor'), ('Compressions', 'compressions'),
            ('Decompressions', 'decompressions'), ('Swapins', 'swapins'), ('Swapouts', 'swapouts'))}
        row = dict(at=time.time(), host=self.name, boot_id=self.boot_id,
                   physical_bytes=self.total, page_bytes=self.page_size,
                   **page_breakdown(vm, self.page_size, self.total),
                   swapins=vm.swapins, swapouts=vm.swapouts,
                   system_used_bytes=used, used_fraction=used/self.total, process_bytes=ru[7],
                   process_peak_bytes=ru[28], rss_bytes=ru[6], process_wired_bytes=ru[5],
                   process_pageins=ru[4], process_read_bytes=ru[16], process_write_bytes=ru[17],
                   process_logical_writes=ru[27], instructions=ru[29], cycles=ru[30],
                   process_cpu_s=time.process_time(), interrupt_wakeups=ru[3],
                   pressure=self.sysctl(b'kern.memorystatus_vm_pressure_level', ctypes.c_int),
                   vm_pages=vm_pages)
        row['vm_other_pages'] = {k: getattr(vm, k) for k in ('free','active','inactive','wired',
            'speculative','purgeable','file_backed','anonymous','uncompressed_in_compressor','faults','cow_faults',
            'pageins','pageouts','reactivations','purges')}
        row['sample_ns'] = time.perf_counter_ns() - start
        return row


@lru_cache(maxsize=1)
def counters():
    return DarwinCounters()


def physical_margins(row, target, stop_free):
    """Signed planning margin and last-resort allocator room for a single Mac."""
    if not 0 < target < 1 - stop_free < 1:
        raise ValueError("Expected 0 < physical target < 1 - stop_free < 1")
    total, free = row["physical_bytes"], row["physical_free_bytes"]
    if (type(total) is not int or type(free) is not int or total <= 0 or not 0 <= free <= total
            or not abs(row["physical_free_fraction"] - free / total) < 1e-8):
        raise RuntimeError("Inconsistent physical memory telemetry")
    used = total - free
    margin = int(total * target) - used
    reserve = int(total * (1 - stop_free)) - used
    if reserve <= 0:
        raise RuntimeError(f"Physical free floor reached on {row['host']}")
    if row["pressure"] != 1 or row.get("thermal", "nominal") not in ("nominal", "fair"):
        raise RuntimeError(f"Pressure or thermal guard on {row['host']}")
    row.update(physical_occupied_bytes=used, physical_margin_bytes=margin, physical_stop_margin_bytes=reserve)
    return reserve


def pending_driver(row, previous):
    """A fall in free pages or a driver release settles growth. Time alone cannot."""
    consumed = max(0, previous["physical_free_bytes"] - row["physical_free_bytes"])
    growth = row["driver_bytes"] - previous["driver_bytes"]
    return max(0, previous.get("pending_driver_bytes", 0) + growth - consumed)


def driver_reserve(row, previous=None):
    """Bound this rank by both its initial headroom and the latest conservative estimate."""
    free, driver = row["physical_free_bytes"], row["driver_bytes"]
    pages = row["vm_pages"]
    identity = (row["host"], row["boot_id"], row["physical_bytes"], pages["Swapins"], pages["Swapouts"])
    initial = free + driver
    pending = 0
    if previous:
        if identity != previous["identity"] or not row["at"] > previous["at"]:
            raise RuntimeError("Stale telemetry or changed boot, capacity or swap; requalify the pool")
        initial = previous["initial"]
        pending = pending_driver(row, previous)
    floor = free - row["physical_stop_margin_bytes"]
    budget = min(initial, free + driver - pending) - floor
    return dict(identity=identity, at=row["at"], physical_free_bytes=free, driver_bytes=driver,
                initial=initial, pending_driver_bytes=pending, budget=budget)


def sample(target=None, *, limit_bytes=None, include_thermal=False, use_physical_free=True,
           release_cache=False, collect_garbage=False, physical_target=None, stop_free=.20,
           previous_reserve=None):
    if physical_target is not None and target is not None:
        raise ValueError("Choose one memory policy")
    if collect_garbage and not release_cache:
        raise ValueError("Garbage collection requires an explicit cache release boundary")
    if release_cache:
        torch.mps.synchronize()
        if collect_garbage:
            collected = gc.collect()
        torch.mps.empty_cache()
    row = counters().read()
    if collect_garbage:
        row["python_collected"] = collected
    if include_thermal:
        if __package__:
            from .resource_probe import thermal_pressure
        else:
            from resource_probe import thermal_pressure
        row['thermal'] = thermal_pressure()
    row['driver_bytes'] = torch.mps.driver_allocated_memory()
    row['tensor_bytes'] = torch.mps.current_allocated_memory()
    if target is not None or physical_target is not None:
        recommended = torch.mps.recommended_max_memory()
        if physical_target is not None:
            # A temporary target crossing must not invalidate a live graph.
            # Allocation failure guards the free floor. The scheduling policy uses the smaller margin.
            room = physical_margins(row, physical_target, stop_free)
            budget = row['driver_bytes'] + room
            if previous_reserve:
                guard = driver_reserve(row, previous_reserve)
                budget = guard["budget"]
                row["pending_driver_bytes"] = guard["pending_driver_bytes"]
                row["planning_margin_bytes"] = row["physical_margin_bytes"] - guard["pending_driver_bytes"]
        else:
            # Keep accepting the old keyword. An estimate that discounts inactive
            # pages must never grant additional allocator headroom.
            total, free = row["physical_bytes"], row["physical_free_bytes"]
            if not 0 < target <= 1 or not 0 < stop_free < 1:
                raise ValueError("Invalid allocation target or free floor")
            if not total * stop_free < free <= total:
                raise RuntimeError("Physical free floor reached before setting the allocator budget")
            used = total - free
            budget = int(total * min(target, 1 - stop_free)) - used + row["driver_bytes"]
        if limit_bytes is not None:
            budget = min(budget, limit_bytes)
        if budget <= 0:
            raise RuntimeError('Existing system memory use is above the training target')
        fraction = min(1., budget / recommended)
        configured = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO')
        if configured is not None and float(configured) > 0:
            fraction = min(fraction, float(configured))
        if physical_target is not None and not 0 <= row['driver_bytes'] < int(recommended * fraction):
            raise RuntimeError("MPS allocation has no safe reserve")
        torch.mps.set_per_process_memory_fraction(fraction)
        row['allocator_budget_bytes'] = int(recommended * fraction)
    return row
