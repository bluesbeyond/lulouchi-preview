"""Build the runtime configuration from verified releases and a fixed inventory."""

import hashlib
from contextlib import contextmanager, nullcontext
import json
import math
import os
import threading
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from ..core.plan import vector
from ..job_files import load, save
from ..monitoring.metrics_log import MetricsLog
from ..core.probe_policy import POLICY
from ..monitoring.probe import watch
from . import qualification
from ..precision import precision_mode


def latencies(project):
    rows = []
    for node in project.nodes[1:]:
        project.route(node)
        target = node["host"].rsplit("@", 1)[-1]
        # All timings come from the coordinator and are measured on the selected link.
        args = (
            ["/sbin/ping6", "-I", project.opts.get("interface", "bridge0")]
            if ":" in target
            else ["/sbin/ping"]
        )
        cmd = [*args, "-n", "-c", "8", "-i", "0.25", "-S", node["bind_address"], target]
        raw = subprocess.check_output(cmd, text=True, timeout=15)
        times = sorted(float(v) for v in re.findall(r"time[=<]([\d.]+)\s*ms", raw))
        if not times:
            raise ValueError(f"No RTT samples for {target}")
        import statistics

        rows.append(
            dict(
                node=node["name"],
                address=target,
                replies=len(times),
                sent=8,
                median_ms=statistics.median(times),
                p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            )
        )
    return rows


def configuration(project):
    files = project.record_for("sync")
    env = project.record_for("env")
    work = project.cfg["workload"]
    settings = project.cfg["training"]
    precision = precision_mode(settings.get("precision", "fp32"))
    names = [n["name"] for n in project.nodes]
    n = len(names)

    def per_node(value, label):
        if isinstance(value, dict):
            if not all(k in value for k in names):
                raise ValueError(f"{label} must include each selected node name, including local")
            value = [value[k] for k in names]
        return vector(value, n, label)

    shards = per_node(settings["shards"], "training.shards")
    micro = per_node(settings["microbatches"], "training.microbatches")
    caps = per_node(settings.get("micro_limits", micro), "training.micro_limits")
    if any(size > cap for size, cap in zip(micro, caps)):
        raise ValueError("Initial microbatch exceeds its configured limit")
    nodes = [
        dict(node, prepared=True, python=env["nodes"][node["name"]]["python"]) for node in project.nodes
    ]
    model = project.cfg["model"]
    code = Path(files["code"]["path"])
    source = (code / model["file"]).resolve(strict=True)
    if not source.is_relative_to(code) or source.suffix != ".py":
        raise ValueError("model.file must be a Python file within the prepared code directory")
    module = ".".join(source.relative_to(code).with_suffix("").parts)
    workload = dict(work, module=module, factory=model["factory"], kwargs=model.get("kwargs", {}))
    losses = [name for name in ("loss", "training_step", "loss_sum_and_count", "loss_sum") if name in work]
    if len(losses) != 1:
        raise ValueError("Set exactly one of workload.loss, workload.training_step, workload.loss_sum_and_count or workload.loss_sum")
    loss_key = losses[0]
    if ("loss_units" in work) != (loss_key == "loss_sum") or (
            loss_key == "loss_sum" and not isinstance(work["loss_units"], str)):
        raise ValueError("Set workload.loss_sum and workload.loss_units together")
    for key in ("dataset", loss_key, "optimizer"):
        if not isinstance(workload.get(key), str):
            raise ValueError(f"Missing [workload].{key} factory")
    cfg = dict(
        workload=workload,
        data_source=settings.get("data_source", "node"),
        model=dict(model, file=str(source)),
        code_dir=str(code),
        seed=settings.get("seed", 197),
        data=files["dataset"]["path"],
        manifest=files["dataset"]["sha256"],
        env_key=env["key"],
        code_digest=files["code"]["sha256"],
        local_node=names[0],
        peers=nodes[1:],
        names=names,
        micro_limits=dict(zip(names, caps)),
        strict_memory=True,
        loader_workers=settings.get("loader_workers", 3),
        runtime=nodes[0]["python"],
        initial_shards=shards,
        initial_micro=micro,
        probe=project.cfg.get("probe", {}),
        require_shard_probe=n > 1,
    )
    from ..core.balance import balance_settings
    if precision == "bf16":
        cfg["precision"] = precision
    balance = balance_settings(settings.get("dynamic_balance", n > 1))
    if balance and n > 1:
        cfg["dynamic_balance"] = balance
    if "mps_limit_bytes" in settings:
        limit = settings["mps_limit_bytes"]
        if type(limit) is not int or limit < 1:
            raise ValueError("training.mps_limit_bytes must be a positive integer")
        cfg["mps_limit_bytes"] = limit
    if "require_native_mps" in settings:
        if type(settings["require_native_mps"]) is not bool:
            raise ValueError("training.require_native_mps must be a boolean")
        cfg["require_native_mps"] = settings["require_native_mps"]
    if "audit_numerics" in settings:
        if type(settings["audit_numerics"]) is not bool:
            raise ValueError("training.audit_numerics must be a boolean")
        cfg["audit_numerics"] = settings["audit_numerics"]
    if "monitoring" in project.cfg:
        cfg["monitoring"] = project.cfg["monitoring"]
    if "mps_cleanup" in settings:
        from ..mps_cleanup import validate_policy
        cfg["mps_cleanup"] = validate_policy(settings["mps_cleanup"])
        if cfg["mps_cleanup"] == "pressure" and "physical_memory_target" not in settings:
            raise ValueError("Set training.physical_memory_target when using pressure cleanup")
    if "physical_memory_target" in settings:
        target = settings["physical_memory_target"]
        if type(target) not in (int, float) or not 0 < target < .80:
            raise ValueError("training.physical_memory_target must leave more than 20% physical free")
        cfg["physical_memory_target"] = target
    if "timeout_seconds" in project.cfg["cluster"]:
        seconds = project.cfg["cluster"]["timeout_seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        cfg["timeout_seconds"] = seconds
    if type(cfg["loader_workers"]) != int or cfg["loader_workers"] < 0:
        raise ValueError("loader_workers must be nonnegative")
    for key, default, lower, upper in (("checkpoint_steps", 25, 1, 1000), ("link_retries", 1, 0, 5)):
        value = settings.get(key, default)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"training.{key} must be an integer between {lower} and {upper}")
        cfg[key] = value
    cfg["identity"] = hashlib.sha256(
        json.dumps([project.identity, cfg], sort_keys=True).encode()
    ).hexdigest()
    cfg["probe_policy"] = POLICY
    return cfg


def prepared_config(project):
    cfg = configuration(project)
    plan = project.record_for("plan")
    if (plan["identity"] != cfg["identity"] or not current_probe(project, cfg, plan)
            or not qualification.reusable(cfg, plan)):
        raise ValueError("Prepared runtime changed; repeat the dataset probe")
    return cfg, workload_config(project, cfg, plan)


def current_probe(project, cfg, plan, *, resume=False):
    if not resume and cfg.get("probe_policy") == POLICY and plan.get("probe_policy") != POLICY:
        return False
    if not resume and plan.get("shard_probe", {}).get("timed_out"):
        return False
    if not cfg.get("require_shard_probe") and (project is None or resume or
                                              not (project.state / "latest-probe.json").exists()):
        return True
    if cfg.get("require_shard_probe") and not qualification.measured_shards(cfg, plan):
        return False
    if resume:
        return True
    try:
        latest = load(project.state / "latest-probe.json")
        return latest["run"] == plan.get("probe_run")
    except (OSError, ValueError, TypeError, KeyError):
        return False


def interrupt_receipt(folder, identity):
    """Read-only checksum check. Never repair slots or deserialize model data here."""
    from ..core.checkpoint import Checkpoints, fingerprint

    files = Checkpoints(folder / "fit-checkpoints", identity)
    for manifest in (files.index, files.mirror):
        try:
            for row in files._manifest(manifest):
                path = files.directory / f"checkpoint-{row['slot']}.pt"
                if path.is_file() and fingerprint(path) == row["sha256"]:
                    return dict(step=row["step"], cursor=row["cursor"], slot=row["slot"])
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            continue
    return dict(step=None, cursor=None, slot=None)


def dispatch(project, action, folder, *, resume=False, purge=None):
    cfg = configuration(project)
    if purge is not None:
        cfg["purge_override"] = purge
    from .workspace import warn
    folder = Path(folder).expanduser().resolve()
    warn(folder, "Run directory")
    if action == "probe":
        print("[probe] checking routes and latency, then preflight", file=sys.stderr, flush=True)
        cfg["latency"] = latencies(project)
    else:
        if folder.exists() and not resume:
            raise FileExistsError(f"Training run directory already exists: {folder}")
        if resume:
            prior = load(folder / "session.json")
            if prior.get("identity") != cfg["identity"]:
                raise ValueError("Run configuration changed; resume with the original prepared job")
        try:
            plan = prior["plan"] if resume else project.record_for("plan")
        except (OSError, ValueError, KeyError, TypeError):
            plan = {}
        qualified = (isinstance(plan, dict) and plan.get("identity") == cfg["identity"]
                     and current_probe(project, cfg, plan, resume=resume)
                     and qualification.reusable(cfg, plan))
        if not qualified:
            if cfg.get("require_shard_probe") or resume:
                raise ValueError(
                    "A matching measured shard probe is required. Run "
                    f"lulouchi prepare probe {shlex.quote(str(project.path))} "
                    "--run-dir runs/shard-probe, then inspect the selection before fitting."
                )
            print("No matching device qualification; automatically running a dataset probe", file=sys.stderr, flush=True)
            dispatch(project, "probe", project.state / "runs" / f"auto-probe-{time.time_ns()}", purge=purge)
            plan = project.record_for("plan")
        if plan["identity"] != cfg["identity"]:
            raise ValueError("Prepared runtime changed during device qualification")
        cfg["plan"] = plan
        cfg["latency"] = plan.get("latency", [])
        cfg["qualification"] = plan["qualification"]
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
        cfg["preflight"] = project.cfg["training"].get("preflight", {})
        save(folder / "session.json", cfg)
    if action == "probe":
        watch(project.path, project.state, folder)
    start = time.monotonic()
    from ..core.fixed_resume import fit_lock
    lease = fit_lock(folder, "fit-launch.lock") if action == "fit" else nullcontext()
    with lease:
        old_timing = {}
        if resume:
            try:
                old_timing = load(folder / "timing.json")
            except FileNotFoundError:
                pass
        try:
            proc, attempts = launch(cfg, action, folder, resume)
            if action == "fit" and proc.returncode in (-2, 130):
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            if action != "fit":
                raise
            elapsed = time.monotonic() - start
            point = interrupt_receipt(folder, cfg["identity"])
            save(folder / "timing.json", dict(process_s=elapsed, exit_code=130, interrupted=True,
                 durable=point, interruptions=[*old_timing.get("interruptions", []), dict(point, exit_code=130)],
                 total_process_s=elapsed + old_timing.get("total_process_s", 0.),
                 attempts=1 + old_timing.get("attempts", 0)))
            command = shlex.join(["lulouchi", "train", "fit", str(project.path), "--run-dir", str(folder),
                                  "--resume", *(["--purge", purge] if purge else [])])
            hint = (f"Verified step={point['step']} cursor={point['cursor']}. After the writer exits run {command}"
                    if point["cursor"] is not None else "No verified checkpoint. Inspect the log before restarting.")
            print(f"[fit] KeyboardInterrupt exit=130. Log: {folder / 'coordinator.log'}\n{hint}",
                  file=sys.stderr, flush=True)
            raise SystemExit(130) from None
        elapsed = time.monotonic() - start
        save(folder / "timing.json", dict(process_s=elapsed, exit_code=proc.returncode,
                                         total_process_s=elapsed + old_timing.get("total_process_s", 0.),
                                         interruptions=old_timing.get("interruptions", []),
                                         attempts=attempts + old_timing.get("attempts", int(resume))))
    if action == "probe" and (folder / "training.sqlite3").is_file():
        from ..reports.inspect_run import probe_status
        published = not proc.returncode and (folder / "selection.json").is_file()
        report = probe_status(folder, published)
        save(folder / "probe-result.json", report)
        print(f"[probe] status={report['status']} accepted={report['completed_layouts']} "
              f"rejections={len(report['rejections'])}", file=sys.stderr, flush=True)
        if report["partial"]:
            ranks = sorted(set(report["shortfall_ranks"]) |
                           {r for row in report["rejections"] for r in row.get("ranks", [])})
            blocked = (report.get("preflight") or {}).get("blocked_ranks", [])
            detail = f", blocked ranks={blocked}" if blocked else ""
            if ranks:
                detail += f", rejected ranks={ranks}"
            retry = folder.with_name(folder.name + "-retry")
            raise ValueError(
                f"Probe {report['status']} ({report['failure_kind']}{detail}). "
                f"lulouchi inspect probe {shlex.quote(str(folder))} and review {folder / 'coordinator.log'}. "
                f"{report['retry']} lulouchi prepare probe {shlex.quote(str(project.path))} "
                f"--run-dir {shlex.quote(str(retry))}"
            )
    if proc.returncode:
        if (folder / "preflight.json").is_file() and not load(folder / "preflight.json").get("ready"):
            raise ValueError(f"Preflight blocked. Run lulouchi inspect preflight {shlex.quote(str(folder))} "
                             f"and review {folder / 'coordinator.log'} before retrying.")
        raise RuntimeError(
            f"{action} failed with exit code {proc.returncode}; see {folder / 'coordinator.log'}"
        )
    if action == "probe":
        plan = load(folder / "selection.json")
        if load(project.state / "latest-probe.json")["run"] != str(folder):
            raise ValueError("A newer shard probe has replaced this selection")
        [setup] = MetricsLog(folder / "training.sqlite3").latest("setup", 1)
        device_history = qualification.record(cfg, plan, setup["members"])
        project.record("plan", identity=cfg["identity"], latency=cfg["latency"], qualification=device_history,
                       probe_run=str(folder), **plan)
        runtime = workload_config(project, cfg, plan)
        save(project.state / "torch.json", runtime)
    return folder


@contextmanager
def probe_output(log):
    """Write every child line to the run log, forwarding progress only to stderr."""
    read, write = os.pipe()
    def drain():
        with os.fdopen(read, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                log.write(line)
                log.flush()
                if line.startswith(("[probe]", "[preflight]", "[fit]", "[audit]")):
                    print(line, end="", file=sys.stderr, flush=True)
    thread = threading.Thread(target=drain, name="probe-log", daemon=True)
    thread.start()
    try:
        yield write
    finally:
        os.close(write)
        thread.join()


def launch(cfg, action, folder, resume):
    limit = cfg.get("link_retries", 0) if action == "fit" else 0
    with (folder / "coordinator.log").open("a" if resume else "w") as log:
        for attempt in range(limit + 1):
            isolation = ["-E", "-s"] if action == "elastic" else []
            argv = [cfg["runtime"], *isolation, "-B", "-m", "lulouchi.core.job", action, str(folder),
                    *(["--resume"] if resume or attempt else [])]
            if "purge_override" in cfg:
                argv.extend(["--purge", cfg["purge_override"]])
            with probe_output(log) if action in ("probe", "fit", "elastic", "audit") else nullcontext(log) as output:
                proc = subprocess.run(argv, cwd=cfg["code_dir"], stdout=output, stderr=subprocess.STDOUT)
            if proc.returncode <= 0 or attempt == limit or not (folder / "last.pt").is_file():
                break
            store = MetricsLog(folder / "training.sqlite3")
            state = store.latest("state", 1)
            if not state or state[0].get("failure_kind") != "link":
                break
            store.append("recovery", dict(action="link_retry", attempt=attempt + 1, reason=state[0]["error"]))
            time.sleep(attempt + 1)
    return proc, attempt + 1


def workload_config(project, cfg, plan):
    cluster = dict(project.cfg["cluster"])
    cluster.pop("inventory", None)
    cluster["workers"] = [dict(node, code_dir=cfg["code_dir"]) for node in cfg["peers"]]
    cluster["shard_weights"] = plan["shards"]
    # Prepared shard proportions and the largest qualified local forward are
    # different constraints. Keep an explicit legacy wave layout unchanged.
    if "microbatch_limits" not in cluster and "microbatches" in plan:
        from ..core.plan import vector
        planned = plan["microbatches"]
        caps = vector(cluster.get("rank_microbatches", planned), len(planned), "cluster.rank_microbatches")
        cluster["rank_microbatches"] = [min(a, b) for a,b in zip(caps, planned, strict=True)]
    return dict(model=cfg["model"], cluster=cluster, training=project.cfg["training"],
                monitoring=project.cfg.get("monitoring", {}))
