"""Create two matched environments and a native pool file from a release wheel."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys

from . import __build__, __version__
from .ssh import ssh_args


DEFAULT_PINS = "torch==2.12.0\ncloudpickle==3.1.2\nnumpy==1.26.4\n"
NODE_SETUP = Path(__file__).with_name("prepare") / "node_setup.py"


def install(node, root, wheelhouse, package):
    base = node["python"]
    if not Path(base).is_absolute() or not root.is_absolute():
        raise ValueError("Use absolute paths for both base interpreters and workspaces")
    if wheelhouse and not Path(wheelhouse).is_absolute():
        raise ValueError("Use an absolute wheelhouse path")
    command = [base, "-I", "-B", "-c", NODE_SETUP.read_text()]
    if "host" in node:
        command = [*ssh_args(node), shlex.join(command)]
    request = dict(package, action="env", workspace=str(root), wheelhouse=wheelhouse)
    result = subprocess.run(command, input=json.dumps(request), text=True, check=True, stdout=subprocess.PIPE)
    return json.loads(result.stdout)["python"]


def setup(args):
    if args.pool.exists():
        raise FileExistsError("Choose a new pool file")
    if args.wheel.name != f"lulouchi-{__version__}-{__build__}-py3-none-any.whl":
        raise ValueError("Use the wheel matching this release")
    data = args.wheel.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if args.sha256 and digest != args.sha256.lower():
        raise ValueError("Release wheel SHA256 mismatch")
    pins = args.requirements.read_text() if args.requirements else DEFAULT_PINS
    for line in pins.splitlines():
        if line.strip() and not line.lstrip().startswith("#") and not re.fullmatch(
                r"[a-zA-Z0-9_.-]+==[a-zA-Z0-9_.+-]+", line.strip()):
            raise ValueError("Use a portable name==version file")
    version = platform.python_version()
    key = hashlib.sha256(json.dumps([version, pins, digest]).encode()).hexdigest()
    package = dict(key=key, version=version, requirements=pins, wheel_name=args.wheel.name,
                   wheel=base64.b64encode(data).decode("ascii"), expected_version=__version__, expected_build=__build__)
    worker = dict(host=args.host, python=args.worker_python)
    if args.bind_address:
        worker["bind_address"] = args.bind_address
    ssh_args(worker)
    local = install(dict(python=sys.executable), args.root, args.wheelhouse, package)
    worker["python"] = install(worker, args.worker_root or args.root,
                               args.worker_wheelhouse or args.wheelhouse, package)
    cmd = [local, "-I", "-B", "-m", "lulouchi.pair_check", "--host", args.host,
           "--python", worker["python"]]
    if args.bind_address:
        cmd.extend(["--bind-address", args.bind_address])
    subprocess.run(cmd, check=True)
    args.pool.parent.mkdir(parents=True, exist_ok=True)
    with args.pool.open("x") as f:
        json.dump(dict(cluster=dict(workers=[worker])), f, indent=2)
    return dict(python=local, pool=str(args.pool), wheel_sha256=digest, repeat_cpu=shlex.join(cmd))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--bind-address")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worker-root", type=Path)
    parser.add_argument("--pool", type=Path, default=Path("pool.json"))
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--wheelhouse")
    parser.add_argument("--worker-wheelhouse")
    print(json.dumps(setup(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
