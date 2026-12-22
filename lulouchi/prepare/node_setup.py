"""Stdlib-only actions executed with the selected base Python on each Mac."""

from contextlib import closing
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import stat
import time
import subprocess
import sys
import tempfile
import venv


def dataless(info):
    return bool(sys.platform == "darwin" and
                getattr(info, "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000))


def require_local(info):
    if dataless(info):
        raise ValueError("Cloud placeholder in input. Run lulouchi prepare workspace PATH --scan "
                         "and use Keep Downloaded in Finder or select a local dataset.")


def fingerprint(directory, excluded=(), *, workspace=None, verify_content=False,
                cache_for=None, counts=None):
    """Revisit every name and stat. A trusted local receipt only saves byte reads."""
    if workspace is None:
        return _scan(directory, excluded, None, True, counts)
    root = Path(workspace) / ".verification"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(Path(cache_for or directory).resolve())).hexdigest()
    with closing(sqlite3.connect(root / (key + ".sqlite3"), timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS files "
                   "(path BLOB PRIMARY KEY, signature TEXT NOT NULL, digest BLOB NOT NULL) WITHOUT ROWID")
        return _scan(directory, excluded, db, verify_content, counts)


def _scan(directory, excluded, db, verify_content, counts):
    require_local(Path(directory).stat())
    digest = hashlib.sha256()
    files = size = reused = 0
    started = last = time.monotonic()

    def progress():
        if counts is not None:
            counts.update(files=files, bytes=size, reused=reused, hashed=files-reused)
            print(f"[sync] files={files} bytes={size} reused={reused} hashed={files-reused} "
                  f"elapsed={time.monotonic()-started:.1f}s", file=sys.stderr, flush=True)

    if counts is not None:
        print("[sync] " + ("full content verification" if verify_content else
              "checking metadata and hashing new or changed files"), file=sys.stderr, flush=True)
    for base, dirs, names in os.walk(directory, onerror=raise_error):
        dirs[:] = sorted(name for name in dirs if name not in excluded)
        names = [name for name in names if name not in excluded]
        for name in sorted(dirs + names):
            path = Path(base, name)
            relative = path.relative_to(directory).as_posix()
            info = path.lstat()
            # Check metadata before any attempt to open an undownloaded cloud file.
            require_local(info)
            if stat.S_ISLNK(info.st_mode):
                link = os.readlink(path)
                if os.path.isabs(link) or not path.resolve(strict=True).is_relative_to(
                    Path(directory).resolve()
                ):
                    raise ValueError(f"Prepared symlink must point inside its input tree: {path}")
                digest.update(json.dumps([relative, "link", link], ensure_ascii=True).encode() + b"\n")
                continue
            kind = "d" if stat.S_ISDIR(info.st_mode) else "x" if info.st_mode & 0o111 else "f"
            digest.update(json.dumps([relative, kind], ensure_ascii=True).encode() + b"\n")
            if kind != "d":
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f"Unsupported dataset entry: {path}")
                name_bytes = os.fsencode(relative)
                signature = _signature(info)
                hit = None
                if db is not None and not verify_content:
                    hit = db.execute("SELECT digest FROM files WHERE path=? AND signature=?",
                                     (name_bytes, signature)).fetchone()
                if hit and type(hit[0]) is bytes and len(hit[0]) == 32:
                    if not os.access(path, os.R_OK):
                        raise PermissionError(f"Unreadable dataset entry: {path}")
                    value = hit[0]
                    reused += 1
                else:
                    with path.open("rb") as source:
                        content = hashlib.sha256()
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            content.update(block)
                    if _signature(path.lstat()) != signature:
                        raise ValueError(f"File changed during verification: {path}")
                    value = content.digest()
                    if db is not None:
                        db.execute("INSERT OR REPLACE INTO files VALUES (?,?,?)",
                                   (name_bytes, signature, value))
                digest.update(value)
                files += 1
                size += info.st_size
                if time.monotonic() - last >= 5:
                    progress()
                    last = time.monotonic()
    progress()
    return dict(sha256=digest.hexdigest(), files=files, bytes=size)


def _signature(info):
    return str((info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns))


def raise_error(exc):
    raise exc


def assets(action, args):
    parent = Path(args["workspace"]) / args["kind"]
    target = parent / args["sha256"]
    parent.mkdir(parents=True, exist_ok=True)
    cache = args["workspace"] if args["kind"] == "dataset" else None
    counts = {}
    if action == "stage":
        if target.exists():
            if target.is_symlink() or not target.is_dir():
                raise ValueError("Expected a managed directory")
            found = fingerprint(target, workspace=cache, counts=counts,
                                verify_content=args.get("verify_content", False))
            if found["sha256"] != target.name:
                raise ValueError(f"Prepared files have changed: {target}")
            return dict(path=str(target), ready=True, verification=counts)
        return dict(path=tempfile.mkdtemp(prefix=".stage-", dir=parent), ready=False)
    temp = Path(args["stage"])
    if temp.parent != parent or not temp.name.startswith(".stage-"):
        raise ValueError("Invalid staging directory")
    if action == "discard":
        shutil.rmtree(temp, ignore_errors=True)
        return {}
    actual = fingerprint(temp, workspace=cache, verify_content=True, cache_for=target, counts=counts)
    if actual["sha256"] != target.name:
        raise ValueError("Transferred tree differs from the source; publication cancelled")
    with (parent / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            if fingerprint(target) != actual:
                raise ValueError("Conflicting prepared dataset")
            shutil.rmtree(temp)
        else:
            temp.rename(target)
    return dict(path=str(target), verification=counts, **actual)


def environment(args):
    root = Path(args["workspace"]) / "envs" / args["key"]
    if platform.python_version() != args["version"]:
        raise ValueError(
            f"Need Python {args['version']}, found {platform.python_version()} at {sys.executable}"
        )
    root.mkdir(parents=True, exist_ok=True)
    python = root / "bin/python"
    with (root / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = root / ".ready"
        runtime_check = [str(python), "-I", "-c", "import lulouchi"]
        if args.get("expected_version"):
            check = "import lulouchi, sys; sys.exit(lulouchi.__version__ != sys.argv[1]"
            expected = [args["expected_version"]]
            if args.get("expected_build") is not None:
                check += " or getattr(lulouchi, '__build__', 1) != int(sys.argv[2])"
                expected.append(str(args["expected_build"]))
            runtime_check = [str(python), "-I", "-c", check + ")", *expected]
        if not ready.exists() or not python.is_file() or subprocess.run(
            runtime_check, stderr=subprocess.DEVNULL
        ).returncode:
            # Relocatable macOS distributions load libpython relative to the base executable.
            venv.EnvBuilder(with_pip=True, symlinks=True).create(root)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                req = Path(tmp) / "requirements.txt"
                req.write_text(args["requirements"])
                wheel = Path(tmp) / Path(args["wheel_name"]).name
                wheel.write_bytes(base64.b64decode(args["wheel"]))
                command = [str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check"]
                if args.get("wheelhouse"):
                    command.extend(["--no-index", "--find-links", args["wheelhouse"]])
                subprocess.run([*command, "-r", str(req), str(wheel)], stdout=sys.stderr, check=True)
                subprocess.run([str(python), "-I", "-m", "pip", "check"], stdout=sys.stderr, check=True)
                subprocess.run(runtime_check, check=True)
            ready.touch()
        else:
            verify = (
                "import importlib.metadata as m,json,sys; "
                "locked=json.load(sys.stdin); "
                "sys.exit(any(m.version(k)!=v for k,v in locked.items()))"
            )
            pins = dict(
                line.strip().split("==", 1)
                for line in args["requirements"].splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
            # Extras select dependencies; package metadata is addressed by distribution name.
            pins = {name.split("[")[0]: v for name, v in pins.items()}
            check = subprocess.run([str(python), "-I", "-c", verify], input=json.dumps(pins), text=True)
            if check.returncode:
                raise ValueError(f"Installed dependency versions have changed in {root}")
    result = dict(python=str(python), version=platform.python_version(), key=args["key"])
    modules = {"mps_mask_count":"mask_count", "mps_linear_rows":"mps_linear_rows"}
    for name in args.get("misc_checks", ()):
        output = subprocess.check_output([str(python), "-I", "-m", "lulouchi.misc." + modules[name],
                                          str(root / ".misc")], text=True)
        result.setdefault("misc", {})[name] = json.loads(output)
    return result


if __name__ == "__main__":
    request = json.load(sys.stdin)
    action = request.pop("action")
    answer = environment(request) if action == "env" else assets(action, request)
    print(json.dumps(answer))
