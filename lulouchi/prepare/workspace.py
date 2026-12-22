"""Check local job locations without opening payloads or changing sync settings."""

import hashlib
import json
import os
from pathlib import Path
import stat
import sys

from .node_setup import dataless

GUIDE = ("Consider pausing sync in the provider or using a local folder under ~/workspace. "
         "On macOS, review System Settings > Apple Account > iCloud > Drive > Desktop & Documents Folders. "
         "Turning it off leaves existing files in iCloud. Check the local copy before training. "
         "Run lulouchi prepare workspace PATH --scan.")


def sync_risk(path):
    """A location hint, never a claim about an account or running transfer."""
    parts = {part.casefold() for p in (path.absolute(), path.resolve()) for part in p.parts}
    if parts.intersection({"mobile documents", "cloudstorage", "icloud drive", "com~apple~clouddocs"}):
        return "cloud-folder"
    if parts.intersection({"desktop", "documents"}):
        return "possible-desktop-documents-sync"
    return None


def default_workspace():
    root = Path.home() / "workspace" / "lulouchi"
    if sync_risk(root):
        raise ValueError("Default workspace resolves to a sync folder. Select a local prepare.workspace.")
    return root


def job_state(config):
    config = Path(config).resolve()
    local = config.parent / ".lulouchi" / config.stem
    if not sync_risk(local):
        return local
    key = hashlib.sha256(os.fsencode(config)).hexdigest()[:20]
    dest = default_workspace() / ".jobs" / key
    if sync_risk(dest):
        raise ValueError("Move the job to a local folder outside cloud storage.")
    return dest


def warn(path, purpose):
    risk = sync_risk(path)
    if risk:
        print(f"[prepare] {purpose} may be synced ({risk}). {GUIDE}", file=sys.stderr, flush=True)
    return risk


def inspect_path(path, scan=False):
    result = dict(location_hint=sync_risk(path), recursive=scan, placeholders=0,
                  placeholder_bytes=0, skipped_links=0, files=0, unscanned_directories=0)
    pending = [path]
    while pending:
        current = pending.pop()
        info = current.lstat()
        if dataless(info):
            result["placeholders"] += 1
            if stat.S_ISREG(info.st_mode):
                result["placeholder_bytes"] += info.st_size
            elif stat.S_ISDIR(info.st_mode):
                result["unscanned_directories"] += 1
        elif stat.S_ISLNK(info.st_mode):
            result["skipped_links"] += 1
        elif stat.S_ISDIR(info.st_mode) and scan:
            with os.scandir(current) as entries:
                pending.extend(Path(entry.path) for entry in entries)
        elif stat.S_ISREG(info.st_mode):
            result["files"] += 1
    return result


def workspace(args):
    paths = [p.expanduser() for p in args.paths]
    if args.create_local:
        dest = args.create_local.expanduser()
        if sync_risk(dest):
            raise ValueError("Choose a local directory outside Desktop, Documents and cloud storage.")
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
        paths.append(dest)
    results = []
    for i, path in enumerate(paths or [Path.cwd()], 1):
        warn(path, f"Location {i}")
        results.append(dict(index=i, **inspect_path(path, args.scan)))
    print(json.dumps(results, indent=2), flush=True)
    if any(item["placeholders"] for item in results):
        raise ValueError("Cloud placeholders detected. Use Finder > Keep Downloaded and recheck.")
    if any(item["skipped_links"] for item in results):
        print("Symlinks skipped. Check their targets separately.", file=sys.stderr)


def add_command(actions):
    cmd = actions.add_parser("workspace", help="Check local folders for cloud sync risks on this Mac")
    cmd.add_argument("paths", nargs="*", type=Path, metavar="PATH", help="Local locations, default current directory")
    cmd.add_argument("--scan", action="store_true", help="Walk metadata only. Skip links and dataless subtrees")
    cmd.add_argument("--create-local", type=Path, metavar="DIR", help="Create a new empty local directory")
    cmd.set_defaults(handler=workspace)
