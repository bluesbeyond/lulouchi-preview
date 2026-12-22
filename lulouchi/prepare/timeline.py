"""Optional first-sync clock, isolated from the training and qualification ledgers."""
from contextlib import contextmanager
import math
from pathlib import Path
import time

from ..job_files import load, save


def summarize(events):
    if not events or events[0]["stage"] != "sync" or events[-1]["stage"] != "fit" or not events[-1]["success"]:
        return None
    start = previous = events[0]["start_s"]
    durations = []
    for entry in events:
        begin, end = entry["start_s"], entry["end_s"]
        if not (math.isfinite(begin) and math.isfinite(end) and previous <= begin <= end):
            return None
        durations.append(end - begin)
        previous = end
    span = previous - start
    return dict(sync_to_fit_s=span, unattributed_gap_s=span-sum(durations),
                failed_probe_s=sum(d for d, e in zip(durations, events) if e["stage"] == "probe" and not e["success"]),
                stages=[dict(stage=e["stage"], success=e["success"], elapsed_s=d)
                        for d, e in zip(durations, events)])


@contextmanager
def stage(project, name, *, start=False, run=None):
    """A missing start stays unknown. Another job or a completed fit ends this series."""
    path = project.state / "first-run-clock.json"
    if start:
        save(path, dict(project=project.identity, events=[], started=time.time_ns()))
    clock = load(path) if path.is_file() else None
    if not clock or clock["project"] != project.identity or clock.get("closed"):
        yield
        return
    begin = time.time()
    success = False
    try:
        yield
        success = True
    finally:
        end = time.time()
        # Refuse ambiguous overlaps instead of double-counting parallel commands.
        current = load(path)
        if current.get("started") == clock["started"]:
            if current != clock:
                current["closed"] = True
            else:
                current["events"].append(dict(stage=name, start_s=begin, end_s=end, success=success))
                if name == "fit" and success:
                    current["closed"] = True
                    data = summarize(current["events"])
                    if data:
                        save(Path(run).expanduser() / "timeline.json", data)
            save(path, current)
