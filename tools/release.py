"""Maintain one framework/skill release. Run from the public Git checkout."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "bluesbeyond/lulouchi-preview"
SKILL = Path("skills/lulouchi")
FILES = ("SKILL.md", "agents/openai.yaml", "references/setup.md",
         "references/integration.md", "references/evidence.md")
GUIDES = ("README.md", "docs/manual/lulouchi-skill.md", "docs/manual/lulouchi-skill.zh-CN.md")
TESTS = ("tests.test_skill_release", "tests.test_skill_commands",
         "tests.test_entrypoints", "tests.test_three_mac_cli")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(root):
    tree = ast.parse((root / "lulouchi/__init__.py").read_text())
    props = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ("__version__", "__build__")}
    version, build = props["__version__"], props["__build__"]
    require(re.fullmatch(r"\d+\.\d+\.\d+(?:a\d+|b\d+|rc\d+)?", version), "Invalid version")
    require(type(build) is int and build > 0, "Invalid build number")
    return version, build


def synchronize(root, write=False):
    """Refresh current pointers only. Historical measurements keep their original versions."""
    version, build = identity(root)
    ref = "release/0.8.1" if version == "0.8.1" else f"v{version}"
    pending = {}
    for path in [root / "setup.cfg", *(root / f for f in GUIDES),
                 *(root / SKILL / f for f in FILES if f.endswith(".md"))]:
        original = text = path.read_text()
        if path.name == "setup.cfg":
            text, count = re.subn(r"(?m)^build_number = \d+$", f"build_number = {build}", text)
            require(count == 1, "Missing wheel build number")
        elif path.is_relative_to(root / SKILL):
            if path.name == "SKILL.md":
                for key, value in (("version", version), ("build", build)):
                    text, count = re.subn(rf'(?m)^  {key}: "[^"]+"$', f'  {key}: "{value}"', text)
                    require(count == 1, f"Missing skill {key}")
            text = re.sub(rf"(github\.com/{REPO}/(?:blob|releases/tag)/)v[\d.]+(?:a\d+|b\d+|rc\d+)?",
                          rf"\g<1>v{version}", text)
        else:
            text, count = re.subn(rf"--repo {REPO} --ref \S+ --path skills/lulouchi",
                                  f"--repo {REPO} --ref {ref} --path skills/lulouchi", text)
            require(count == 1, f"Missing or duplicate skill installer in {path}")
        if original != text:
            pending[path] = text
    if not write:
        require(not pending, "Run python tools/release.py sync and review " +
                ", ".join(str(p.relative_to(root)) for p in pending))
    for path, text in pending.items():
        path.write_text(text)
        print("Updated", path.relative_to(root))


def skill_files(root):
    folder = root / SKILL
    require(not (root / "skills").is_symlink() and not folder.is_symlink(), "Linked skill root")
    actual = set()
    for path in folder.rglob("*"):
        require(not path.is_symlink(), f"Linked skill entry {path}")
        if not path.is_dir():
            require(path.is_file() and not path.stat().st_mode & 0o111, f"Unsafe skill entry {path}")
            actual.add(path.relative_to(folder).as_posix())
    require(actual == set(FILES), f"Unexpected or missing skill files: {actual ^ set(FILES)}")
    return {"LICENSE": (root / "LICENSE").read_bytes(),
            **{"lulouchi/" + f: (folder / f).read_bytes() for f in FILES}}


def check(root):
    import yaml  # Maintainers only. Never imported by the wheel.
    skill_files(root)
    synchronize(root)
    header = (root / SKILL / "SKILL.md").read_text().split("---\n", 2)
    require(len(header) == 3 and not header[0] and header[2].strip(), "Invalid SKILL.md")
    data = yaml.safe_load(header[1])
    version, build = identity(root)
    require(set(data) == {"name", "description", "metadata"} and data["name"] == "lulouchi"
            and isinstance(data["description"], str) and 0 < len(data["description"]) <= 1024
            and data["metadata"] == {"version": version, "build": str(build)}, "Invalid skill header")
    info = yaml.safe_load((root / SKILL / "agents/openai.yaml").read_text())
    require(set(info) == {"interface"} and info["interface"]["display_name"] == "Lulouchi"
            and "$lulouchi" in info["interface"]["default_prompt"]
            and info["interface"]["short_description"], "Invalid skill interface")
    subprocess.run([sys.executable, "-B", "-m", "unittest", *TESTS], cwd=root, check=True)


def pack_skill(root, output):
    files = skill_files(root)
    with zipfile.ZipFile(output, "x") as archive:
        for name, contents in files.items():
            entry = zipfile.ZipInfo(name)
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(entry, contents, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as archive:
        require(archive.namelist() == list(files) and
                all(archive.read(k) == v for k, v in files.items()), "Skill ZIP differs from source")


def manifest(folder, names):
    return "".join(f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n"
                   for name in sorted(names))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def smoke_wheel(root, wheel, scratch):
    """The same command tests must run without the source package or Codex installed."""
    subprocess.run([sys.executable, "-I", "-m", "venv", str(scratch)], check=True)
    python = scratch / "bin/python"
    subprocess.run([python, "-I", "-m", "pip", "install", "--no-index", "--no-deps", wheel],
                   cwd=scratch, check=True)
    version, build = identity(root)
    actual = subprocess.check_output([scratch / "bin/lulouchi", "--version"], cwd=scratch, text=True)
    require(actual.strip() == f"lulouchi {version} (Build {build})", "Wrong installed version")
    for suite in ("test_three_mac_cli.py", "test_skill_commands.py"):
        subprocess.run([python, "-I", "-B", "-m", "unittest", "discover", "-s", root / "tests",
                        "-p", suite], cwd=scratch, check=True)


def build(output, commit):
    version, build_number = identity(ROOT)
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        require(os.environ.get("GITHUB_REF_NAME") == f"v{version}", "Tag differs from the framework")
    prefix = f"lulouchi-{version}"
    archive = output / f"{prefix}-source.tar.gz"
    zip_path = output / f"{prefix}-{build_number}-skill.zip"
    wheel = output / f"{prefix}-{build_number}-py3-none-any.whl"
    git("archive", "--format=tar.gz", f"--prefix={prefix}/", "-o", str(archive), commit)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        with tarfile.open(archive) as contents:
            require(all(m.isfile() or m.isdir() for m in contents), "Unexpected source link")
            contents.extractall(scratch, filter="data")
        root = scratch / prefix
        require((root / "RELEASE_COMMIT").read_text().strip() == commit, "Source commit missing")
        check(root)
        pack_skill(root, zip_path)
        env = dict(os.environ, SOURCE_DATE_EPOCH=git("show", "-s", "--format=%ct", commit))
        subprocess.run([sys.executable, "-I", "-m", "pip", "wheel", "--no-deps", "--no-index",
                        "--no-build-isolation", "--no-cache-dir", "--wheel-dir", output, "."],
                       env=env, cwd=root, check=True)
        with zipfile.ZipFile(wheel) as package:
            require(all(name.startswith(("lulouchi/", f"{prefix}.dist-info/"))
                        for name in package.namelist()), "Unexpected wheel content")
            require(not any(name.endswith("SKILL.md") for name in package.namelist()),
                    "Skill must remain optional")
        smoke_wheel(root, wheel, scratch / "venv")
    names = (archive.name, wheel.name, zip_path.name)
    (output / "SHA256SUMS").write_text(manifest(output, names))
    require({f.name for f in output.iterdir()} == {*names, "SHA256SUMS"}, "Unexpected output files")


def verify(folder, rebuilt):
    """A rewritten checksum file must not make stale or substituted artifacts pass."""
    require(not folder.is_symlink() and folder.is_dir(), "Expected a release folder")
    require(sorted(f.name for f in folder.iterdir()) == sorted(f.name for f in rebuilt.iterdir()),
            "Release files differ from this build")
    for asset in rebuilt.iterdir():
        supplied = folder / asset.name
        require(not supplied.is_symlink() and supplied.is_file()
                and supplied.read_bytes() == asset.read_bytes(), f"Mismatch: {asset.name}")


def draft(folder, commit, notes):
    """Only an existing public tag at this commit can receive a new, unpublished draft."""
    version, build_number = identity(ROOT)
    tag = f"v{version}"
    require(version != "0.8.1", "v0.8.1 predates bundled skills. Its assets are frozen.")
    require(git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}") == commit, "Wrong local tag")
    existing = subprocess.check_output(["gh", "api", "--paginate", f"repos/{REPO}/releases?per_page=100",
                                        "--jq", ".[].tag_name"], text=True).splitlines()
    require(tag not in existing, "A draft or release already exists for this tag")
    remote = subprocess.check_output(["gh", "api", f"repos/{REPO}/commits/refs/tags/{tag}",
                                      "--jq", ".sha"], text=True).strip()
    require(remote == commit, "Wrong remote tag")
    require(notes.strip(), "Supply release notes")
    digest = hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest()
    body = (f"{notes.rstrip()}\n\nFramework and optional Codex Skill · {version} Build {build_number}\n\n"
            f"Source commit `{commit}`  \nSHA256SUMS `{digest}`\n\n"
            f"[Optional skill and installation](https://github.com/{REPO}/blob/{tag}/"
            "docs/manual/lulouchi-skill.md#optional-codex-skill). Training works without Codex.\n")
    flags = ["--prerelease"] if re.search("[a-z]", version) else []
    subprocess.run(["gh", "release", "create", tag, "--repo", REPO, "--draft", "--verify-tag",
                    "--latest=false", *flags,
                    "--title", f"Lulouchi {version} · Build {build_number}", "--notes-file", "-",
                    *sorted(folder.iterdir())], input=body, text=True, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="refresh skill version, install refs and wheel build")
    commands.add_parser("check", help="test skill documents and public CLI offline")
    for name in ("build", "verify", "draft"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        if name == "draft":
            command.add_argument("--notes", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "sync":
        skill_files(ROOT)
        synchronize(ROOT, write=True)
        return
    if args.command == "check":
        check(ROOT)
        return
    require(sys.version_info >= (3, 12), "Build releases with Python 3.12 or later")
    require(not git("status", "--porcelain", "--untracked-files=normal"), "Commit changes first")
    commit = git("rev-parse", "HEAD")
    if args.command == "build":
        require(not args.folder.exists(), "Select a new output directory")
    elif args.command == "draft":
        require(identity(ROOT)[0] != "0.8.1", "The existing v0.8.1 release is frozen")
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        build(fresh, commit)
        if args.command == "build":
            shutil.copytree(fresh, args.folder)
        verify(args.folder, fresh)
        print("Verified", commit, hashlib.sha256((fresh / "SHA256SUMS").read_bytes()).hexdigest(),
              "SHA256SUMS")
        if args.command == "draft":
            draft(fresh, commit, args.notes.read_text())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release check failed: {error}")
