"""Cross-node memory preflight before starting a Lulouchi training session."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .pool_config import read_config
from .ssh import ssh_args


def transient_interpreter(report):
    """A bare Python process in one interior sample can trigger one new clean window."""
    samples = report.get("samples", [])
    busy = [(i, p) for i, sample in enumerate(samples)
            for p in sample.get("processes", []) if not p["allowed"]]
    if len(busy) != 1 or report["ready"]:
        return False
    i, process = busy[0]
    return (0 < i < len(samples)-1 and process["role"] == "Python interpreter"
            and report["reasons"] == [f"PID {process['pid']} Python interpreter present during sampling"])


def check(config, required_gib=None, output=None, samples=3, interval=4, observer_commands=None,
          *, verify_idle=False, observe_app=None, require_quiet=True, purge="auto", physical_target=None, for_probe=False):
    if purge not in ("auto", "off"):
        raise ValueError("purge must be auto or off")
    nodes=[None,*read_config(config)['cluster']['workers']]
    required_gib=[0.]*len(nodes) if required_gib is None else required_gib
    if len(required_gib)!=len(nodes) or any(not math.isfinite(n) or n<0 for n in required_gib):
        raise ValueError("Provide one finite, nonnegative headroom in GiB per node")
    if samples<2 or not math.isfinite(interval) or interval<=0:
        raise ValueError("Take at least two samples separated by a positive interval")
    if observe_app is not None and (not verify_idle or not observe_app.strip() or "/" in observe_app):
        raise ValueError("Use --verify-idle and a macOS application name with --observe-app")
    if type(require_quiet) is not bool:
        raise ValueError("require_quiet must be a boolean")
    probe=Path(__file__).with_name('train_clean_node.py')
    source = probe.read_bytes()
    # Use identical system readers even if the worker has a different base Python.
    helpers = probe.with_name("resource_probe.py").read_bytes()
    source = (b"import sys, types\n"
              b"reader = types.ModuleType('lulouchi.resource_probe')\n"
              b"sys.modules[reader.__name__] = reader\n"
              + b"exec(" + repr(helpers).encode() + b", reader.__dict__)\n" + source)
    observers = observer_commands if observer_commands is not None else {}
    def valid_observer(entry):
        return (isinstance(entry, dict) and all(isinstance(entry.get(k), str) for k in ("command", "script", "sha256"))
                and bool(entry["command"].strip()) and re.fullmatch("[a-f0-9]{64}", entry["sha256"]))
    if not isinstance(observers, dict) or not all(
        isinstance(items, list) and all(valid_observer(v) for v in items)
        for items in observers.values()
    ):
        raise ValueError("observer_commands must map node names to command, script and SHA-256 records")
    def cpu_above(report, *, persistent=False):
        values = report.get("idle_window", {}).get("system_cpu_pct", [])
        compare = min if persistent else max
        return compare(values, default=0) > 60

    def one(item):
        node,need=item
        name = node.get("name", node["host"]) if node else "local"
        parts=[str(need),str(0 if node else os.getpid()),str(samples),str(interval),
               json.dumps(observers.get(name, []))]
        if verify_idle:
            parts.append("idle")
            if observe_app:
                parts.append(observe_app)
        if not require_quiet:
            parts.append("--record-processes")
        parts.append("--cache-policy=" + json.dumps(dict(purge="off" if prior else purge,
                                                        physical_target=physical_target, observe_load=True)))
        cmd=([*ssh_args(node),shlex.join([node['python'],'-',*parts])] if node else
             [sys.executable,str(probe),*parts])
        try:
            output=subprocess.check_output(cmd,input=source if node else None,
                                           timeout=100+samples*interval)
            return json.loads(output)
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            return dict(host=node['host'] if node else 'localhost',ready=False,reasons=[type(exc).__name__])
    def annotate(rows):
        from .probe_capacity import margin
        for node in rows:
            if physical_target and node.get("samples") and node.get("physical_bytes"):
                free = min(s["physical_free_bytes"] for s in node["samples"])
                node["probe_margin"] = margin(node["physical_bytes"], free, physical_target)

    prior = None
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        results=list(pool.map(one,zip(nodes,required_gib)))
        high = any(cpu_above(r) for r in results)
        transient = any(transient_interpreter(r) for r in results)
        annotate(results)
        short = for_probe and any(r.get("probe_margin", {}).get("remaining_bytes", 0) < 0 for r in results)
        if (short or high or transient) and all(r["ready"] or transient_interpreter(r) for r in results):
            prior = results
            if short:
                print("[preflight] probe reserve shortfall. Rechecking all nodes once without another "
                      "system cache request.", file=sys.stderr, flush=True)
            elif high:
                # A transient utilization spike is not a workload warning.
                time.sleep(min(interval, 5))
            else:
                print("[preflight] transient Python interpreter observed, repeating the complete preflight once",
                      file=sys.stderr, flush=True)
            results=list(pool.map(one,zip(nodes,required_gib)))
            annotate(results)
            for before, after in zip(prior, results):
                if before.get("physical_bytes") != after.get("physical_bytes") or before.get("host") != after.get("host"):
                    after["ready"] = False
                    after["reasons"].append("node changed between sampling windows")
                if not after["ready"]:
                    continue
                if any(before["samples"][-1][key] != after["samples"][0][key]
                       for key in ("swapins", "swapouts")):
                    after["ready"] = False
                    after["reasons"].append("swap counters changed between sampling windows")
    report=dict(at=time.time(),ready=all(r['ready'] for r in results),nodes=results)
    if prior:
        reason = "probe_reserve" if short else ("cpu_advisory" if high else "transient_interpreter")
        report.update(previous_window=prior, retry_reason=reason)
    from .probe_capacity import reserve_status
    report["reserve_status"], report["shortfall_ranks"] = reserve_status(results)
    for label, readings in (("initial", prior or []), ("final", results)):
        for index, reading in enumerate(readings):
            budget = reading.get("probe_margin")
            if budget:
                status = reading.get("disk_cache", {}).get("status", "unknown")
                deficit = max(0, -budget["remaining_gib"])
                print(f"[preflight] {label} rank={index} ready={reading['ready']} "
                      f"min margin={budget['remaining_gib']:+.2f} GiB shortfall={deficit:.2f} GiB "
                      f"cache={status} workload capacity unconfirmed", file=sys.stderr, flush=True)
    for index, node in enumerate(results):
        cache = node.get("disk_cache", {})
        if cache.get("attempted"):
            print(f"[preflight] rank={index} disk cache purge {cache['status']}, "
                  f"observed free change {cache['free_change_bytes']/2**30:+.2f} GiB", file=sys.stderr, flush=True)
        if prior and cpu_above(prior[index], persistent=True) and cpu_above(node, persistent=True):
            print(f"[preflight] rank={index} system CPU remains above 60%. Continuing. "
                  "These processes use CPU (% of one core).", file=sys.stderr, flush=True)
            for busy in node.get("cpu_advisory", []):
                print(f"[preflight] PID {busy['pid']} {busy['executable']!r} "
                      f"{busy['minimum_pct']:.0f}% or more over {busy['observed_s']}s. {busy['advice']}",
                      file=sys.stderr, flush=True)
        else:
            node.pop("cpu_advisory", None)
    if output:
        path=Path(output)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n')
        tmp.replace(path)
    if not report['ready']:
        raise RuntimeError('Preflight blocked: '+' | '.join(r['host']+' '+', '.join(r['reasons']) for r in results if r['reasons']))
    return report
