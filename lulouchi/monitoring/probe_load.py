"""Optional per-host counters. Read DRAM on the rank and background CPU on the meter thread."""
import ctypes as C
import math
import os
import re
import subprocess
import time
from contextlib import ExitStack


class Bandwidth:
    """Discover byte counters or the labeled DCS bandwidth states on this host."""
    def __init__(self):
        self.resources = ExitStack()
        self.sources = []
        self.bands = {}
        try:
            p, u, l = C.c_void_p, C.c_uint64, C.c_long
            io = C.CDLL("/usr/lib/libIOReport.dylib")
            cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

            def bind(lib, name, result, *args):
                func = getattr(lib, name)
                func.argtypes, func.restype = list(args), result
                return func

            create = bind(cf, "CFStringCreateWithCString", p, p, C.c_char_p, C.c_uint32)
            self.release = bind(cf, "CFRelease", None, p)
            self.string = bind(cf, "CFStringGetCString", C.c_bool, p, C.c_char_p, l, C.c_uint32)
            self.get = bind(cf, "CFDictionaryGetValue", p, p, p)
            self.count = bind(cf, "CFArrayGetCount", l, p)
            self.at = bind(cf, "CFArrayGetValueAtIndex", p, p, l)
            channels = bind(io, "IOReportCopyChannelsInGroup", p, p, p, u, u, u)
            subscribe = bind(io, "IOReportCreateSubscription", p, p, p, C.POINTER(p), u, p)
            self.sample = bind(io, "IOReportCreateSamples", p, p, p, p)
            self.name = bind(io, "IOReportChannelGetChannelName", p, p)
            self.unit = bind(io, "IOReportChannelGetUnitLabel", p, p)
            self.value = bind(io, "IOReportSimpleGetIntegerValue", C.c_int64, p, C.c_int)
            self.bins = bind(io, "IOReportStateGetCount", C.c_int, p)
            self.label = bind(io, "IOReportStateGetNameForIndex", p, p, C.c_int)
            self.residence = bind(io, "IOReportStateGetResidency", u, p, C.c_int)

            def own(obj):
                if obj:
                    self.resources.callback(self.release, obj)
                return obj

            def string(s):
                return own(create(None, s.encode(), 0x08000100))

            self.key = string("IOReportChannels")

            def source(group, subgroup):
                ch = own(channels(string(group), string(subgroup), 0, 0, 0))
                out = p()
                sub = own(subscribe(None, ch, C.byref(out), 0, None)) if ch else None
                if out.value:
                    own(out)
                return (sub, out) if sub and out.value else None

            amc = source("AMC Stats", "Perf Counters")
            if amc and self.values(amc, None) is not None:
                self.sources = [(amc, None)]
            else:
                for i in range(2):
                    item = source(f"PMP{i}", "DCS BW")
                    if item and self.values(item, i) is not None:
                        self.sources.append((item, i))
                if len(self.sources) != 2:
                    self.sources.clear()
        except (AttributeError, OSError, ValueError, C.ArgumentError):
            self.sources.clear()
        if not self.sources:
            self.resources.close()

    def text(self, value):
        data = C.create_string_buffer(128)
        return data.value.decode() if value and self.string(value, data, len(data), 0x08000100) else ""

    def values(self, source, die):
        sample = self.sample(*source, None)
        if not sample:
            return None
        try:
            array = self.get(sample, self.key)
            if not array:
                return None
            values = {}
            for j in range(self.count(array)):
                channel = self.at(array, j)
                name = self.text(self.name(channel))
                if die is None and name in ("DCS RD", "DCS WR"):
                    if name in values or self.text(self.unit(channel)) != "B":
                        return None
                    values[name] = self.value(channel, 0)
                if die is not None and name == f"AMCC{die} RD+WR":
                    if values:
                        return None
                    for idx in range(self.bins(channel)):
                        label = re.fullmatch(r"(\d+)\s*GB/s", self.text(self.label(channel, idx)).strip())
                        if not label or int(label[1]) in values:
                            return None
                        values[int(label[1])] = self.residence(channel, idx)
            if die is None:
                if len(values) == 2 and min(values.values()) >= 0:
                    return (values["DCS RD"], values["DCS WR"])
            elif values and min(values) < 256 <= max(values):
                # Reject a missing bin or a reset hidden by growth in other bins.
                previous = self.bands.get(die)
                if previous is not None and previous.keys() != values.keys():
                    return None
                self.bands[die] = values
                if previous is not None and any(v < previous[k] for k, v in values.items()):
                    return None
                return sum(v for k, v in values.items() if k >= 256), sum(values.values())
        finally:
            self.release(sample)

    def snapshot(self):
        try:
            parts = [self.values(source, die) for source, die in self.sources]
        except (AttributeError, OSError, ValueError, C.ArgumentError):
            return None
        if parts and all(p is not None for p in parts):
            return ("bytes" if self.sources[0][1] is None else "residency", parts)

    def mark(self):
        """Timestamp one local reading. Never align raw counters between hosts."""
        return time.monotonic(), self.snapshot()

    def close(self):
        self.resources.close()


def _complete(snapshot):
    if not isinstance(snapshot, (tuple, list)) or len(snapshot) != 2:
        return False
    kind, parts = snapshot
    if kind not in ("bytes", "residency") or not isinstance(parts, (tuple, list)):
        return False
    if len(parts) != (1 if kind == "bytes" else 2):
        return False
    return all(isinstance(pair, (tuple, list)) and len(pair) == 2
               and all(type(x) is int and x >= 0 for x in pair)
               and (kind == "bytes" or pair[0] <= pair[1]) for pair in parts)


def bandwidth_delta(previous, current):
    """RD + WR bytes or the mean high-band fraction on both controllers."""
    if not _complete(previous) or not _complete(current) or previous[0] != current[0]:
        return {}
    changes = [(a - c, b - d) for (a, b), (c, d) in zip(current[1], previous[1], strict=True)]
    if any(min(pair) < 0 for pair in changes):
        return {}
    if current[0] == "bytes":
        return {"dram_bytes": sum(changes[0])}
    if all(total > 0 and high <= total for high, total in changes):
        residency = sum(high / total for high, total in changes) / len(changes)
        return {"dram_high_residency": residency}
    return {}


def bandwidth_interval(start, end):
    """Return one complete, positive-duration interval, or no evidence."""
    if not all(isinstance(mark, (tuple, list)) and len(mark) == 2 for mark in (start, end)):
        return {}
    begin, previous = start
    finish, current = end
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (begin, finish)):
        return {}
    duration = finish - begin
    if not math.isfinite(duration) or duration <= 0:
        return {}
    delta = bandwidth_delta(previous, current)
    return dict(duration_s=duration, **delta) if delta else {}


def process_snapshot():
    """Anonymous CPU accounting. Exclude this rank and its DataLoader descendants."""
    table = {}
    raw = subprocess.check_output(["/bin/ps", "-axo", "pid=,ppid=,time="], timeout=1, text=True)
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) != 3:
            continue
        pid, parent, clock = fields
        days, _, clock = clock.rpartition("-")
        seconds = 0.
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part)
        table[int(pid)] = (int(parent), seconds + 86400 * int(days or 0))
    family = {os.getpid()}
    while new := {pid for pid, (parent, _) in table.items() if parent in family and pid not in family}:
        family.update(new)
    return {pid: usage for pid, usage in table.items() if pid not in family}


class ProbeLoad:
    """The asynchronous background sampler has no access to rank DRAM intervals."""

    def __init__(self):
        self.previous = None

    def read(self):
        try:
            processes = process_snapshot()
        except (OSError, ValueError, subprocess.SubprocessError):
            processes = None
        now = time.time()
        previous = self.previous
        self.previous = (now, processes)
        if previous is None or not 0 < now - previous[0] <= 5:
            return {}
        at, old = previous
        row = dict(interval_start=at, interval_end=now)
        if old is not None and processes is not None:
            seconds = sum(
                cpu - old[pid][1] for pid, (parent, cpu) in processes.items()
                if pid in old and old[pid][0] == parent and cpu >= old[pid][1]
            )
            row["background_cpu_cores"] = seconds / (now - at)
        return row
