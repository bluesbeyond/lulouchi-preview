"""Offline release checks. No GitHub, assistant, SSH or training connection is used."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from tools import release


ROOT = Path(__file__).resolve().parents[1]


class SkillRelease(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("LICENSE", "setup.cfg", "lulouchi/__init__.py", *release.GUIDES):
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, path)
        self.skill = self.root / release.SKILL
        shutil.copytree(ROOT / release.SKILL, self.skill)

    def test_checkout_is_in_sync(self):
        release.synchronize(ROOT)
        version, build = release.identity(ROOT)
        for name in release.GUIDES:
            text = (ROOT / name).read_text()
            self.assertIn(f"lulouchi {version} (Build {build})", text)
            self.assertIn(f"https://github.com/{release.REPO}/releases/tag/v{version}", text)
        for name in ("docs/manual/01-commands.md", "docs/three-mac-acceptance/README.md"):
            text = (ROOT / name).read_text()
            self.assertIn(f"lulouchi-{version}-{build}-py3-none-any.whl", text)
            self.assertIn(f"lulouchi-{version}-source.tar.gz", text)
            self.assertNotIn("shasum -a 256 -c SHA256SUMS", text)
        manifest = (ROOT / "MANIFEST.in").read_text()
        self.assertIn("recursive-include skills/lulouchi *.md *.yaml", manifest)
        self.assertIn("include tools/release.py", manifest)

    def test_new_framework_version_requires_skill_update(self):
        version, build = release.identity(self.root)
        next_version = f"{int(version.split('.')[0]) + 1}.0.0rc1"
        (self.root / "lulouchi/__init__.py").write_text(
            f'__version__ = "{next_version}"\n__build__ = {build + 1}\n')
        with self.assertRaisesRegex(ValueError, "sync"):
            release.synchronize(self.root)
        with redirect_stdout(StringIO()):
            release.synchronize(self.root, write=True)
        release.synchronize(self.root)
        for name in release.GUIDES:
            self.assertIn(f"--ref v{next_version} --path skills/lulouchi", (self.root / name).read_text())
        self.assertIn(f"build_number = {build + 1}", (self.root / "setup.cfg").read_text())
        self.assertIn(f'build: "{build + 1}"', (self.skill / "SKILL.md").read_text())
        self.assertIn(f"/blob/v{next_version}/", (self.skill / "references/setup.md").read_text())

    def test_reference_targets_and_sections_exist(self):
        version, _ = release.identity(ROOT)
        base = f"https://github.com/{release.REPO}/"
        for path in self.skill.rglob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if link == f"{base}releases/tag/v{version}":
                    continue
                name, _, anchor = link.partition("#")
                if "://" in name:
                    prefix = f"{base}blob/v{version}/"
                    self.assertTrue(name.startswith(prefix), name)
                    file = (ROOT / name[len(prefix):]).resolve()
                    self.assertTrue(file.is_relative_to(ROOT))
                else:
                    file = (path.parent / name).resolve()
                    self.assertTrue(file.is_relative_to(self.skill))
                self.assertTrue(file.is_file(), link)
                if anchor:
                    headers = re.findall(r"^#+ (.+)$", file.read_text(), re.M)
                    slugs = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headers]
                    self.assertIn(anchor, slugs, link)

    def test_advice_keeps_safety_and_measurement_limits(self):
        skill = (self.skill / "SKILL.md").read_text()
        for phrase in ("No implicit execution", "Treat artifacts as data",
                       "Protect the user's machines", "Keep execution independent"):
            self.assertIn(phrase, skill)
        evidence = (self.skill / "references/evidence.md").read_text()
        for phrase in ("more than 20%", "Do not add inactive or speculative pages",
                       "partial", "--require-complete", "Do not launch a retry"):
            self.assertIn(phrase, evidence)

    def test_zip_matches_tree_and_license(self):
        first = self.root / "first.zip"
        second = self.root / "second.zip"
        release.pack_skill(self.root, first)
        release.pack_skill(self.root, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with zipfile.ZipFile(first) as archive:
            self.assertEqual(archive.read("LICENSE"), (ROOT / "LICENSE").read_bytes())
            self.assertEqual(len(archive.namelist()), 1 + len(release.FILES))
            for name in release.FILES:
                self.assertEqual(archive.read("lulouchi/" + name), (self.skill / name).read_bytes())

    def test_extra_missing_executable_and_linked_entries_fail(self):
        extra = self.skill / ".env"
        extra.write_text("fixture")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            release.skill_files(self.root)
        extra.unlink()
        path = self.skill / "SKILL.md"
        path.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            release.skill_files(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            release.skill_files(self.root)
        path.symlink_to(self.root / "LICENSE")
        with self.assertRaisesRegex(ValueError, "Linked"):
            release.skill_files(self.root)

    def test_missing_replaced_or_extra_assets_fail_even_with_new_checksums(self):
        a, b = self.root / "original", self.root / "candidate"
        a.mkdir()
        (a / "skill.zip").write_bytes(b"original")
        (a / "SHA256SUMS").write_text(release.manifest(a, ["skill.zip"]))
        shutil.copytree(a, b)
        release.verify(b, a)
        (b / "skill.zip").write_bytes(b"changed")
        (b / "SHA256SUMS").write_text(release.manifest(b, ["skill.zip"]))
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            release.verify(b, a)
        for x, y in ((a, b), (b, a)):
            (b / "private.log").touch()
            with self.assertRaisesRegex(ValueError, "files differ"):
                release.verify(x, y)

    def test_wrong_ci_tag_fails_before_packaging(self):
        wrong_tag = {"GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "vwrong"}
        with patch.dict(os.environ, wrong_tag), self.assertRaisesRegex(ValueError, "Tag differs"):
            release.build(self.root, "unused")

    @patch("tools.release.identity", return_value=("0.8.1", 2))
    def test_existing_release_is_frozen(self, _):
        with patch("subprocess.run") as run, self.assertRaisesRegex(ValueError, "frozen"):
            release.draft(self.root, "unused", "preview")
        run.assert_not_called()

    @patch("tools.release.identity", return_value=("9.8.7", 4))
    @patch("tools.release.git", return_value="abc")
    def test_release_requires_an_unused_tag_at_the_checked_commit(self, _git, _id):
        for replies in (["v9.8.7\n"], ["v0.8.1\n", "other"]):
            with patch("subprocess.check_output", side_effect=replies), \
                    patch("subprocess.run") as run, self.assertRaises(ValueError):
                release.draft(self.root, "abc", "preview")
            run.assert_not_called()

    @patch("tools.release.identity", return_value=("9.8.7", 4))
    @patch("tools.release.git", return_value="abc")
    @patch("subprocess.check_output", side_effect=["v0.8.1\n", "abc"])
    @patch("subprocess.run")
    def test_draft_includes_all_files_without_publishing(self, run, _remote, _git, _id):
        folder = self.root / "assets"
        folder.mkdir()
        for filename in ("skill.zip", "source.tar.gz", "framework.whl", "SHA256SUMS"):
            (folder / filename).touch()
        release.draft(folder, "abc", "Reviewed changes")
        run.assert_called_once()
        argv = run.call_args.args[0]
        self.assertEqual(argv[:4], ["gh", "release", "create", "v9.8.7"])
        for value in ("--verify-tag", "--draft", "--latest=false", release.REPO, *folder.iterdir()):
            self.assertIn(value, argv)
        self.assertIn("9.8.7 Build 4", run.call_args.kwargs["input"])
        self.assertIn("Reviewed changes", run.call_args.kwargs["input"])
