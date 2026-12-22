"""Coordinator-side preparation for a user-owned workload and dataset."""

import base64
import hashlib
import ipaddress
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from threading import Event, Thread
from time import monotonic

from ..job_files import load, save
from ..pool_config import read_config
from ..ssh import ssh_args
from .node_setup import fingerprint, require_local
from .workspace import default_workspace, job_state, warn

CODE_EXCLUDES = (
    ".git",
    ".env",
    ".venv",
    ".lulouchi",
    "__pycache__",
    "build",
    "dist",
    "results",
    "run-archive",
)
NODE_SETUP = Path(__file__).with_name("node_setup.py")


@contextmanager
def waiting_for(stage, *, interval=15.0):
    """Keep stdout machine-readable while a blocking operation owns its output."""
    done = Event()
    start = monotonic()

    def status():
        while not done.wait(interval):
            elapsed = monotonic() - start
            print(f"{stage} still waiting elapsed={elapsed:.1f}s", file=sys.stderr, flush=True)

    worker = Thread(target=status, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()


class Project:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve(strict=True)
        require_local(self.path.stat())
        self.cfg = read_config(self.path)
        opts = self.cfg["prepare"]
        self.opts = opts
        self.workspace = (Path(opts["workspace"]).expanduser() if "workspace" in opts
                          else default_workspace() / "objects")
        if not self.workspace.is_absolute():
            raise ValueError("prepare.workspace must be the same absolute path on every Mac")
        warn(self.workspace, "Managed workspace")
        warn(self.path.parent, "Job directory")
        self.state = job_state(self.path)
        local = dict(
            name="local", python=sys.executable, base_python=opts.get("base_python", sys.executable)
        )
        self.nodes = [local]
        for entry in self.cfg["cluster"]["workers"]:
            self.nodes.append(dict(entry, name=entry.get("name") or entry["host"]))
        names = [n["name"] for n in self.nodes]
        hosts = [n["host"] for n in self.nodes[1:]]
        if any(not isinstance(n, str) or not n or "/" in n or n in (".", "..") for n in names):
            raise ValueError("Use a node name without path components")
        if len(set(names)) != len(names) or len(set(hosts)) != len(hosts):
            raise ValueError("Each participating Mac needs a unique name and host")
        self.identity = hashlib.sha256(
            json.dumps(
                [str(self.workspace), self.opts, self.cfg["cluster"]["workers"]], sort_keys=True
            ).encode()
        ).hexdigest()

    def source(self, key):
        return (self.path.parent / Path(self.opts[key]).expanduser()).resolve(strict=True)

    def record(self, name, **values):
        save(self.state / (name + ".json"), dict(project=self.identity, **values))

    def record_for(self, name):
        try:
            doc = load(self.state / (name + ".json"))
        except FileNotFoundError as exc:
            action = "probe" if name == "plan" else name
            raise ValueError(f"Missing {name} receipt. Run lulouchi prepare {action} "
                             f"{shlex.quote(str(self.path))} for this configuration first.") from exc
        if doc["project"] != self.identity:
            raise ValueError(f"Configuration changed; repeat the {name} preparation")
        return doc

    def route(self, node):
        if "host" not in node:
            return
        address = node["host"].rsplit("@", 1)[-1]
        source = node.get("bind_address")
        if not source:
            raise ValueError("Set the worker's Thunderbolt bind_address before synchronization")
        destination = ipaddress.ip_address(address.split("%")[0])
        ipaddress.ip_address(source.split("%")[0])
        interface = self.opts.get("interface", "bridge0")
        family = ["-inet6"] if destination.version == 6 else []
        route = subprocess.check_output(["/sbin/route", "-n", "get", *family, address], text=True)
        info = subprocess.check_output(["/sbin/ifconfig", interface], text=True)
        if not re.search(
            r"^\s*interface:\s*" + re.escape(interface) + r"\s*$", route, re.M
        ) or source.split("%")[0] not in re.findall(r"\binet6?\s+([^\s%]+)", info):
            raise ValueError(f"{address} / {source} does not use configured interface {interface}")

    def node_setup(self, node, action, **fields):
        py = node.get("base_python") or node.get("python") or "/usr/bin/python3"
        argv = [py, "-c", NODE_SETUP.read_text()]
        if "host" in node:
            argv = [*ssh_args(node), shlex.join(argv)]
        p = subprocess.run(
            argv,
            input=json.dumps(dict(action=action, workspace=str(self.workspace), **fields)),
            text=True,
            stdout=subprocess.PIPE,
        )
        if p.returncode:
            # Never expand the remote bootstrap source or wheel in a CLI traceback.
            raise ValueError(f"Node {node['name']} failed during {action} (exit {p.returncode}). "
                             "See the node diagnostic above.")
        return json.loads(p.stdout)

    def sync(self, *, verify_content=False):
        inputs = {key: self.source(key) for key in ("code", "dataset")}
        for key, path in inputs.items():
            warn(path, key)
            require_local(path.stat())
            if (
                not path.is_dir()
                or self.workspace.resolve().is_relative_to(path)
                or path.is_relative_to(self.workspace.resolve())
            ):
                raise ValueError("Choose an input directory separate from the managed workspace")
        if inputs["dataset"].is_relative_to(inputs["code"]):
            raise ValueError(
                "Point prepare.code at the workload code directory separate from the dataset"
            )
        for node in self.nodes[1:]:
            self.route(node)
        versions = {}
        verification = {}
        for key, path in inputs.items():
            excludes = CODE_EXCLUDES if key == "code" else ()
            print(f"[sync] checking source {key}", file=sys.stderr, flush=True)
            counts = {}
            metadata = fingerprint(path, excludes, workspace=self.workspace if key == "dataset" else None,
                                   verify_content=verify_content, counts=counts)
            evidence = verification[key] = dict(source=counts, nodes={})
            if not metadata["files"]:
                raise ValueError(f"Empty {key} source")
            for node in self.nodes:
                print(f"[sync] {key} node {node['name']}", file=sys.stderr, flush=True)
                params = dict(kind=key, sha256=metadata["sha256"], verify_content=verify_content)
                stage = self.node_setup(node, "stage", **params)
                if stage["ready"]:
                    evidence["nodes"][node["name"]] = stage.get("verification", {})
                    continue
                print(f"[sync] transferring {metadata['files']} files ({metadata['bytes']} bytes)",
                      file=sys.stderr, flush=True)
                dest = stage["path"]
                command = ["/usr/bin/rsync", "-a"]
                for item in excludes:
                    command.extend(["--exclude", item])
                try:
                    with ExitStack() as stack:
                        if "host" in node:
                            ssh = ssh_args(node)
                            host = ssh[-1]
                            if ":" in host:
                                # macOS openrsync splits even bracketed IPv6 at the first colon.
                                # Give rsync a plain label. SSH still receives the exact configured host.
                                tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                                wrapper = tmp / "transport"
                                wrapper.write_text("#!/bin/sh\nshift\nexec " + shlex.join(ssh) + ' "$@"\n')
                                wrapper.chmod(0o700)
                                command.extend(["-e", shlex.quote(str(wrapper))])
                                host = "worker"
                            else:
                                command.extend(["-e", shlex.join(ssh[:-1])])
                            dest = host + ":" + shlex.quote(dest)
                        with waiting_for(f"[sync] {key} transfer"):
                            subprocess.run([*command, "--", str(path) + "/", dest + "/"], check=True)
                    published = self.node_setup(node, "publish", stage=stage["path"], **params)
                    evidence["nodes"][node["name"]] = published.get("verification", {})
                finally:
                    self.node_setup(node, "discard", stage=stage["path"], **params)
            versions[key] = dict(metadata, path=str(self.workspace / key / metadata["sha256"]))
        self.record("sync", **versions, verification=verification)
        # Return the same asset descriptor on the initial and all subsequent syncs.
        return versions

    def env(self, wheel=None, requirements=None, wheelhouse=None):
        ref = self.opts.get("reference_python", sys.executable)
        version = subprocess.check_output(
            [ref, "-c", "import platform; print(platform.python_version())"], text=True
        ).strip()
        if requirements:
            req = Path(requirements).read_text()
        else:
            req = subprocess.check_output(
                [ref, "-m", "pip", "freeze", "--exclude", "lulouchi"], text=True
            )
        for line in req.splitlines():
            if (
                line.strip()
                and not line.lstrip().startswith("#")
                and not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:\[[a-zA-Z0-9_,.-]+\])?==[^\s;/]+", line.strip())
            ):
                raise ValueError(
                    "Use a portable lock with name==version on each line; pass it with --requirements"
                )
        with tempfile.TemporaryDirectory() as temp:
            if not wheel:
                source = NODE_SETUP.parents[2]
                if not (source / "pyproject.toml").is_file():
                    raise ValueError("Pass the installed Lulouchi release with --wheel")
                # Wheel builds must not inherit stale modules from an earlier build/lib.
                tree = Path(temp) / "source"
                tree.mkdir()
                for name in ("pyproject.toml", "setup.cfg", "README.md", "LICENSE", "NOTICE.md"):
                    shutil.copy2(source / name, tree / name)
                shutil.copytree(source / "LICENSES", tree / "LICENSES")
                shutil.copytree(
                    source / "lulouchi",
                    tree / "lulouchi",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
                source = tree
                env = dict(os.environ, SOURCE_DATE_EPOCH="315532800")
                index_args = ["--no-index", "--find-links", wheelhouse] if wheelhouse else []
                subprocess.run(
                    [ref, "-m", "pip", "wheel", "--no-deps", *index_args, "-w", temp, str(source)],
                    check=True,
                    env=env,
                    stdout=sys.stderr,
                )
                (wheel,) = Path(temp).glob("lulouchi-*.whl")
            wheel = Path(wheel)
            if not wheel.name.startswith("lulouchi-") or wheel.suffix != ".whl":
                raise ValueError("Use a lulouchi wheel")
            payload = wheel.read_bytes()
            key = hashlib.sha256(
                json.dumps([version, req, hashlib.sha256(payload).hexdigest()]).encode()
            ).hexdigest()
            from .. import __build__, __version__
            args = dict(
                version=version,
                expected_version=__version__,
                expected_build=__build__,
                key=key,
                requirements=req,
                wheel_name=wheel.name,
                wheel=base64.b64encode(payload).decode(),
                wheelhouse=wheelhouse,
            )
            checks = self.cfg.get("misc", {}).get("checks", [])
            if not isinstance(checks, list) or any(c not in ("mps_mask_count", "mps_linear_rows") for c in checks):
                raise ValueError("Supported misc.checks: mps_mask_count, mps_linear_rows")
            args["misc_checks"] = checks
            nodes = {}
            for index, node in enumerate(self.nodes, 1):
                stage = f"[env] node {index}/{len(self.nodes)}"
                print(stage, file=sys.stderr, flush=True)
                with waiting_for(stage):
                    nodes[node["name"]] = self.node_setup(node, "env", **args)
        self.record("env", nodes=nodes, requirements=req, version=version, key=key)
        return nodes
