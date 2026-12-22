"""Preparation CLI; imports no Torch until the managed interpreter starts a job."""

import json
from pathlib import Path
import time

from .project import Project


def validate_wheel(path):
    from email.parser import BytesParser
    from zipfile import BadZipFile, ZipFile
    from .. import __build__, __version__
    name = f"lulouchi-{__version__}-{__build__}-py3-none-any.whl"
    if not path.is_file() or path.name != name:
        raise ValueError(f"Check --wheel {path}. Expected an existing {name} before sync.")
    try:
        with ZipFile(path) as wheel:
            prefix = f"lulouchi-{__version__}.dist-info/"
            meta = BytesParser().parsebytes(wheel.read(prefix + "METADATA"))
            tags = BytesParser().parsebytes(wheel.read(prefix + "WHEEL"))
            if (meta["Name"].lower(), meta["Version"], tags["Build"]) == ("lulouchi", __version__, str(__build__)):
                return
    except (BadZipFile, KeyError, OSError, AttributeError) as exc:
        raise ValueError("Unreadable --wheel. Verify the release checksums before sync.") from exc
    raise ValueError(f"Wheel metadata does not match {name}")


def prepare(args):
    from .session import dispatch
    from .timeline import stage

    if args.action in ("env", "all") and args.wheel:
        validate_wheel(args.wheel)
    project = Project(args.config)
    if args.action in ("sync", "all"):
        with stage(project, "sync", start=args.start_clock):
            print(json.dumps(project.sync(verify_content=args.verify_content), indent=2), flush=True)
    if args.action in ("env", "all"):
        with stage(project, "env"):
            print(json.dumps(project.env(args.wheel, args.requirements, args.wheelhouse), indent=2), flush=True)
    if args.action in ("probe", "all"):
        where = args.run_dir or project.state / "runs" / f"probe-{time.time_ns()}"
        with stage(project, "probe"):
            print(dispatch(project, "probe", where, purge=args.purge), flush=True)


def add_commands(parser):
    from .workspace import add_command
    from . import cases

    actions = parser.add_subparsers(dest="action", required=True)
    add_command(actions)
    cases.add_commands(actions)
    for cmd, help_text in (
        ("sync", "Stage and verify code and dataset on the configured Thunderbolt links"),
        ("env", "Replicate a reference Python environment into isolated virtualenvs"),
        ("probe", "Measure the current workload, RTT and candidate per-node batch sizes"),
        ("all", "Synchronize files, provision Python and probe the real workload"),
    ):
        p = actions.add_parser(cmd, help=help_text)
        p.add_argument("config")
        if cmd in ("sync", "all"):
            p.add_argument("--start-clock", action="store_true",
                           help="Begin a new first-sync to fit timeline for this job. Omit on retries.")
            p.add_argument("--verify-content", action="store_true",
                           help="Rehash every dataset file, including unchanged local snapshots")
        if cmd in ("env", "all"):
            p.add_argument("--wheel", type=Path)
            p.add_argument("--requirements", type=Path, help="Portable dependency lock (name==version)")
            p.add_argument(
                "--wheelhouse", help="Existing wheel directory at the same path on every node"
            )
        if cmd in ("probe", "all"):
            p.add_argument("--purge", choices=("auto", "off"),
                           help="Disk cache request at preflight (default auto, no privilege escalation)")
            p.add_argument("--run-dir", type=Path, help="New directory for this measurement")
        p.set_defaults(handler=prepare)
