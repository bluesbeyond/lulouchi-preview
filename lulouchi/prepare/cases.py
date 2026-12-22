"""Build ready-to-edit jobs from a pool without starting a training process."""
import hashlib
import ipaddress
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
from urllib.request import Request, urlopen

from ..pool_config import read_config
from .node_setup import require_local
from .workspace import sync_risk, default_workspace

ARCHIVE = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz"
ASSETS = Path(__file__).resolve().parents[1] / "starter"
WORKER_NAMES = ("Studio1", "MacBook")  # Legacy example defaults.


def check_local(path):
    if sync_risk(path):
        raise ValueError("Use a local directory outside Desktop, Documents and cloud storage")
    if path.is_symlink():
        raise ValueError("Use a local input without symbolic links")
    require_local(path.stat())


def check_fresh(paths):
    for p in paths:
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"{p.name} already exists. Choose a fresh case directory.")


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def copy_existing(source, destination):
    check_local(source)
    count = 0
    for category in sorted(source.iterdir()):
        label = category.name.split("_", 1)[0]
        if not category.is_dir() or not label.isdecimal() or not 0 <= int(label) < 10_000:
            continue
        check_local(category)
        for image in sorted(category.iterdir()):
            if not image.is_file() or image.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            check_local(image)
            if any(c in category.name + image.name for c in "\r\n"):
                raise ValueError("Unexpected newline in an image path")
            output = destination / category.name / image.name
            output.parent.mkdir(exist_ok=True)
            shutil.copyfile(image, output)
            count += 1
            if count == 128:
                return count
    return count


def prefix(archive_path, images=None, root=Path(".")):
    destination = root / "prefix"
    manifest = root / "prefix-sha256.txt"
    if destination.exists() or manifest.exists():
        raise ValueError("Use a workspace without an existing prefix or manifest")
    pending = destination.with_suffix(".partial")
    pending.mkdir()
    count = copy_existing(images, pending) if images else extract_archive(archive_path, pending)
    if count != 128:
        raise ValueError(f"Expected 128 JPEGs, got {count}")
    destination = pending.rename(destination)
    files = sorted(destination.glob("*/*"))
    size = sum(item.stat().st_size for item in files)
    with manifest.open("x") as receipt:
        for path in files:
            with path.open("rb") as source:
                sha = hashlib.sha256(source.read()).hexdigest()
            print(f"{sha}  {path.relative_to(root).as_posix()}", file=receipt)
    print(f"{count} JPEGs | {len(list(destination.iterdir()))} classes | {size:,} bytes")


def extract_archive(archive_path, pending):
    if archive_path:
        check_local(archive_path)
    request = Request(ARCHIVE, headers={"Range": "bytes=0-16777215"})
    stream = open(archive_path, "rb") if archive_path else urlopen(request, timeout=60)
    count = 0
    with stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            if (path.is_absolute() or len(path.parts) != 3 or path.parts[0] != "train_mini"
                    or ".." in path.parts or "\n" in member.name or "\r" in member.name):
                raise ValueError("Unexpected path in the iNaturalist archive")
            label = path.parent.name.split("_", 1)[0]
            if not label.isdecimal() or not 0 <= int(label) < 10_000:
                raise ValueError("Unexpected class ID in the iNaturalist archive")
            target = pending / path.parent.name / path.name
            target.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as image, target.open("xb") as output:
                shutil.copyfileobj(image, output)
            count += 1
            if count == 128:
                break
    return count


def workers_for(args):
    """Resolve a normal pool inventory or the old example's explicit worker triples."""
    if getattr(args, "pool", None):
        workers = read_config(args.pool)["cluster"]["workers"]
        if not workers:
            raise ValueError("The supplied pool has no selected workers. Check lulouchi pool list.")
    else:
        workers = [dict(name=name, host=host, bind_address=bind, python=python)
                   for name, (host, bind, python) in zip(WORKER_NAMES, args.worker)]
    if len(workers) > 2 or len(getattr(args, "worker", ())) > 2:
        raise ValueError("This example accepts one or two workers")
    names, addresses = {"local"}, set()
    selected = []
    for entry in workers:
        host, bind = entry.get("host", ""), entry.get("bind_address", "")
        python = entry.get("base_python") or entry.get("python", "")
        name = entry.get("name", f"worker-{len(selected) + 1}")
        if not name or name in names or name in (".", "..") or "/" in name:
            raise ValueError("Use distinct worker names without path components")
        destination = ipaddress.ip_address(host.rsplit("@", 1)[-1].split("%")[0])
        source = ipaddress.ip_address(bind.split("%")[0])
        if destination in addresses or source == destination:
            raise ValueError("Use distinct worker IPs and a separate controller address")
        if destination.version != source.version or not Path(python).is_absolute():
            raise ValueError("Use matching literal IPs and an absolute worker interpreter")
        worker = dict(entry, name=name, python=entry.get("python", python), base_python=python)
        if args.ssh_config:
            worker["ssh_config"] = str(args.ssh_config.resolve(strict=True))
        selected.append(worker)
        addresses.add(destination)
        names.add(name)
    return selected


def configure(args):
    root = getattr(args, "directory", Path("."))
    budget = getattr(args, "probe_seconds", None)
    if budget is not None and not 1 <= budget <= 600:
        raise ValueError("--probe-seconds must be between 1 and 600")
    workers = workers_for(args)
    workspace = args.workspace or default_workspace() / "objects"
    if not workspace.is_absolute() or not args.base_python.is_absolute():
        raise ValueError("Use absolute paths for --workspace and --base-python")
    if sync_risk(workspace) or sync_risk(root):
        raise ValueError("Keep both the case and the managed workspace outside synced directories")
    observers = None
    if getattr(args, "observers", None):
        observers = json.loads(args.observers.read_text())
        if not isinstance(observers, dict) or set(observers) - {"local", *(w["name"] for w in workers)}:
            raise ValueError("Use a reviewed observer mapping for the selected Macs")
    if hasattr(args, "directory"):
        inputs = args.images or args.archive
        if inputs:
            check_local(inputs)
            if inputs.is_dir() and root.resolve().is_relative_to(inputs.resolve()):
                raise ValueError("Keep the case directory outside the input tree")
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        prefix(args.archive, args.images, root)

    (root / "workload").mkdir()
    (root / "runs").mkdir(exist_ok=True)
    (root / "receipts").mkdir(exist_ok=True)
    shutil.copyfile(ASSETS / "inat_workload.py", root / "workload/model.py")
    cases = (
        ("single", 0, [8], [4], []),
        ("pair", 1, [5, 3], [3, 2], [[4, 4], [6, 2]]),
        ("three", 2, [4, 3, 1], [2, 2, 1], [[5, 2, 1], [3, 4, 1], [4, 2, 2]]),
        ("elastic-source", 2, [4, 3, 1], [2, 2, 1], [[5, 2, 1], [3, 4, 1], [4, 2, 2]]),
    )
    for label, count, shards, micros, candidates in cases:
        if count > len(workers):
            continue
        repeated = label == "elastic-source"
        cfg = dict(
            cluster=dict(workers=workers[:count], timeout_seconds=30),
            prepare=dict(code="workload", dataset="prefix", workspace=str(workspace),
                         interface=args.interface, base_python=str(args.base_python), reference_python=sys.executable),
            model=dict(file="model.py", factory="network", kwargs=dict(classes=10000)),
            workload=dict(dataset="repeated_dataset" if repeated else "dataset", loss="loss", optimizer="optimizer",
                          shard_contract="rank_local_sample_mean"),
            training=dict(seed=197, loader_workers=0, shards=shards, microbatches=micros,
                          micro_limits=[4, 3, 2][:count+1], mps_limit_bytes=4294967296,
                          preflight=dict(require_quiet=False)),
            probe=dict(seconds=120, windows=2, sample_offsets=[0, 4 * sum(shards)],
                       strategy="layouts" if candidates else "calibrate",
                       min_gain=.02 if candidates and not repeated else 0,
                       refinements=2 if candidates and not repeated else 0,
                       candidates=[dict(shards=plan, microbatches=micros) for plan in candidates]),
        )
        if hasattr(args, "directory"):
            cfg["probe"]["seconds"] = budget or (240 if count == 2 else 120)
            settings = cfg["training"]
            settings.pop("preflight")
            if observers:
                names = {"local", *(w["name"] for w in workers[:count])}
                settings["preflight"] = dict(observer_commands={k: v for k, v in observers.items() if k in names})
            settings.update(physical_memory_target=.60, mps_cleanup="pressure", require_native_mps=True)
            if getattr(args, "audit_numerics", False) and not repeated:
                settings.update(audit_numerics=True, dynamic_balance=False, checkpoint_steps=4)
        write(root / f"job-{label}.json", cfg)
        names = ["local", *(node["name"] for node in workers[:count])]
        print(f"job-{label}.json | {' + '.join(names)} | effective batch {sum(shards)}")


def epoch(topology, images):
    check_local(images.expanduser())
    images = images.expanduser().resolve(strict=True)
    if not images.is_dir():
        raise ValueError("Use an existing train_mini directory")
    job = json.loads(Path(f"job-{topology}.json").read_text())
    if len(job["cluster"]["workers"]) != ("single", "pair", "three").index(topology):
        raise ValueError("Generate a matching job with prepare init first")
    job["prepare"]["dataset"] = str(images)
    plans = {
        "single": [([1280], [256]), ([1280], [320]), ([1280], [384])],
        "pair": [([768, 512], [256, 100]), ([768, 512], [384, 320]),
                 ([768, 512], [432, 352]), ([776, 504], [416, 352]),
                 ([704, 576], [352, 288]), ([640, 640], [320, 320])],
        "three": [(sizes, [n // 2 for n in sizes]) for sizes in
                  ([560, 480, 240], [560, 464, 256], [576, 448, 256],
                   [528, 480, 272], [512, 448, 320], [512, 432, 336])],
    }[topology]
    caps = {"single": [384], "pair": [432, 352], "three": [288, 240, 176]}[topology]
    training = job["training"]
    training.pop("mps_limit_bytes", None)
    training.pop("audit_numerics", None)
    training.pop("dynamic_balance", None)
    training.update(checkpoint_steps=25, mps_cleanup="pressure", require_native_mps=True)
    training.get("preflight", {}).pop("require_quiet", None)
    training.update(shards=plans[0][0], microbatches=plans[0][1], micro_limits=caps,
                    physical_memory_target=.60)
    job["probe"] = dict(strategy="layouts", seconds=600, windows=2, sample_offsets=[0, 250000],
                        min_gain=0, refinements=0, selection="balanced",
                        candidates=[dict(shards=s, microbatches=m) for s, m in plans[1:]])
    write(Path(f"job-epoch-{topology}.json"), job)
    print(f"job-epoch-{topology}.json | {len(plans)} layouts | effective batch 1280 | 60% ceiling")


def elastic():
    from .project import Project
    from .session import configuration, current_probe
    from .qualification import reusable

    def verified(label, ranks):
        source = Project(f"job-{label}.json")
        session = configuration(source)
        plan = source.record_for("plan")
        if (len(session["names"]) != ranks or plan["identity"] != session["identity"]
                or not plan.get("qualification") or not current_probe(source, session, plan)
                or plan.get("shard_probe", {}).get("timed_out")
                or not reusable(session, plan)):
            raise ValueError(f"Repeat the complete qualification probe for job-{label}.json")
        return source, session, plan

    check_fresh([Path("pool-elastic.json"), Path("job-elastic.json")])
    project, cfg, history = verified("elastic-source", 3)
    _, pair, baseline = verified("pair", 2)
    # The candidate workload repeats the prefix. Its complete three-device
    # qualification must match the initial pair and seed before we use its widths.
    pair_devices = baseline["qualification"]["devices"]
    full_devices = history["qualification"]["devices"]
    if (cfg["names"][:2] != pair["names"]
            or any(pair_devices.get(n) != full_devices.get(n) for n in pair["names"])
            or baseline["qualification"]["initial_model"] != history["qualification"]["initial_model"]
            or any(pair[k] != cfg[k] for k in ("env_key", "code_digest", "manifest", "seed"))
            or sum(baseline["shards"]) != sum(cfg["initial_shards"])):
        raise ValueError("Pair and candidate qualification disagree. Reprepare both in this workspace.")
    pool = dict(cluster=dict(workers=cfg["peers"], selection=".lulouchi/elastic-allocation.json"))
    cfg["plan"] = {key: baseline[key] for key in ("shards", "microbatches")}
    cfg["preflight"] = project.cfg["training"].get("preflight", {})
    candidate = cfg["names"][-1]
    cfg["elastic"] = dict(pool="pool-elastic.json", initial_workers=cfg["names"][1:2], candidate=candidate,
                          history=str(project.state / "plan.json"), microbatch=1,
                          probe_samples=8, window=5, probe_seconds=90, max_steps=96, live_membership=True)
    write(Path("pool-elastic.json"), pool)
    write(Path("job-elastic.json"), cfg)
    print(f"job-elastic.json | measured baseline {baseline['shards']} | candidate {candidate} | 96 updates maximum")


def recovery(topology=None):
    from lulouchi.prepare.project import Project
    from lulouchi.prepare.session import configuration

    # Preserve the original three-node exercise, including its fixed-pair rescue pool.
    if topology is None:
        topology = "three" if Path("job-elastic-source.json").exists() else "pair"
    source = f"job-{topology}.json"
    if topology == "three" and not Path(source).exists():
        source = "job-elastic-source.json"
    peers = configuration(Project(source))["peers"]
    if len(peers) != {"pair": 1, "three": 2}[topology]:
        raise ValueError("Prepare the requested topology before generating recovery jobs")
    jobs = [("pair", peers[:1])]
    if topology == "three":
        jobs.append(("three", peers))
    check_fresh(Path(f"{prefix}-recovery-{name}.json") for name, _ in jobs for prefix in ("pool", "job"))
    model = Path("recovery_model.py")
    if model.is_symlink():
        raise ValueError("Refusing a linked recovery model")
    content = (ASSETS / "recovery_workload.py").read_bytes()
    if model.exists() and model.read_bytes() != content:
        raise FileExistsError("Use a new directory to avoid overwriting recovery_model.py")
    if not model.exists():
        with model.open("xb") as out:
            out.write(content)
    for name, peers in jobs:
        workers = [{k: node[k] for k in ("name", "host", "bind_address", "python", "ssh_config") if k in node}
                   for node in peers]
        pool = dict(model=dict(file="recovery_model.py", factory="build_model"),
                    cluster=dict(workers=workers, timeout_seconds=10, shard_weights=[1] * (1 + len(workers))))
        write(Path(f"pool-recovery-{name}.json"), pool)
        job = dict(pool=f"pool-recovery-{name}.json", workload="recovery_model.py",
                   seed=197, samples_per_epoch=120, epochs=8, global_batch=12, batch_sizes=[3, 6, 12],
                   initial_batch=6, checkpoint_steps=4, max_retries=3, require_nominal_thermal=True)
        write(Path(f"job-recovery-{name}.json"), job)
    print("Recovery jobs | deterministic fixture | 960 observations / 80 updates | effective batch 12")


def create(args):
    if sync_risk(Path.cwd()):
        raise ValueError("Use a local case directory outside synced storage")
    if args.action == "init":
        configure(args)
    elif args.action == "epoch":
        epoch(args.topology, args.images)
    elif args.action == "elastic":
        elastic()
    elif args.action == "recovery":
        recovery(args.topology)


def add_commands(actions):
    job = actions.add_parser("init", help="Create iNaturalist jobs and a verified 128-image prefix")
    job.add_argument("directory", type=Path, help="New local case directory")
    inputs = job.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", type=Path, help="Existing train_mini directory")
    inputs.add_argument("--archive", type=Path, help="Local train_mini.tar.gz")
    inputs.add_argument("--download", action="store_true", help="Stream the public archive prefix")
    job.add_argument("--pool", type=Path, help="Existing pool with one or two selected workers, in order")
    job.add_argument("--base-python", type=Path, default=Path(sys.executable))
    job.add_argument("--interface", default="bridge0")
    job.add_argument("--workspace", type=Path)
    job.add_argument("--ssh-config", type=Path)
    job.add_argument("--observers", type=Path, help="Reviewed preflight observer records keyed by pool name")
    job.add_argument("--probe-seconds", type=int, help="Override short probe budgets (120 s, three Macs 240 s)")
    job.add_argument("--audit-numerics", action="store_true", help="Include per-update digests on fixed prefix jobs")
    job.set_defaults(handler=create, worker=[])
    full = actions.add_parser("epoch", help="Expand a generated prefix job to a 1,280-image effective batch")
    full.add_argument("--images", type=Path, required=True)
    full.add_argument("--topology", choices=("single", "pair", "three"), required=True)
    full.set_defaults(handler=create)
    actions.add_parser("elastic", help="Build a live membership job from qualified pair and pool plans").set_defaults(handler=create)
    drill = actions.add_parser("recovery", help="Create a deterministic recovery fixture with prepared interpreters")
    drill.add_argument("--topology", choices=("pair", "three"), required=True)
    drill.set_defaults(handler=create)
