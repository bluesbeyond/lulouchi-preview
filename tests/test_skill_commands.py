"""Exercise the published skill examples against the CLI, including a wheel-only install."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shlex
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lulouchi import __build__, __version__
from lulouchi.__main__ import main


SKILL = Path(__file__).resolve().parents[1] / "skills/lulouchi"


def examples(name):
    text = (SKILL / f"references/{name}.md").read_text()
    for block in re.findall(r"~~~sh\n(.*?)\n~~~", text, re.S):
        for line in block.replace("\\\n", " ").splitlines():
            args = shlex.split(line, comments=True)
            if not args:
                continue
            if args[:4] == ["$PY", "-I", "-B", "-m"]:
                args = args[4:]
            if args[0] != "lulouchi":
                raise ValueError("Only native CLI examples are allowed")
            yield args[1:]


class SkillCommands(unittest.TestCase):
    def test_installed_version_and_build_match_skill(self):
        header = (SKILL / "SKILL.md").read_text().split("---\n", 2)[1]
        self.assertIn(f'  version: "{__version__}"\n', header)
        self.assertIn(f'  build: "{__build__}"\n', header)

    def test_commands_parse_without_dispatch(self):
        with patch.object(argparse.ArgumentParser, "parse_args", autospec=True,
                          side_effect=SystemExit(0)) as parse, self.assertRaises(SystemExit):
            main(["--help"])
        parser = parse.call_args.args[0]
        commands = []
        for name in ("setup", "integration", "evidence"):
            for args in examples(name):
                with self.subTest(reference=name, args=args):
                    commands.append(args)
                    if args in (["--version"], ["train", "--help"]):
                        with redirect_stdout(StringIO()), self.assertRaises(SystemExit) as stop:
                            parser.parse_args(args)
                        self.assertEqual(stop.exception.code, 0)
                    else:
                        parser.parse_args(args)
        self.assertIn(["inspect", "probe", "--require-complete", "$PROBE"], commands)
        self.assertIn(["inspect", "compare-fit", "$BASELINE", "$CANDIDATE"], commands)
        self.assertGreaterEqual(len(commands), 8)

    def test_setup_writes_and_lists_a_synthetic_pool_only(self):
        create, show = examples("setup")
        self.assertEqual(create[:3], ["pool", "write", "pool.toml"])
        self.assertEqual(show, ["pool", "list", "pool.toml"])
        with TemporaryDirectory() as folder, patch("subprocess.Popen", side_effect=AssertionError), \
                patch("socket.create_connection", side_effect=AssertionError):
            targets = {"pool.toml": str(Path(folder) / "pool.toml")}
            for i in (1, 2):
                targets[f"$HOST{i}"] = f"worker@192.0.2.{i + 1}"
                targets[f"$BIND{i}"] = "192.0.2.1"
                targets[f"$PY{i}"] = f"/opt/env {i}/bin/python"
            with redirect_stdout(StringIO()):
                main([targets.get(arg, arg) for arg in create])
            with redirect_stdout(StringIO()) as stdout:
                main([*show[:2], targets["pool.toml"]])
            nodes = json.loads(stdout.getvalue())
            self.assertEqual([n["name"] for n in nodes], ["local", "W1", "W2"])
            for i in (1, 2):
                self.assertEqual(nodes[i]["python"], targets[f"$PY{i}"])
                self.assertEqual(nodes[i]["host"], targets[f"$HOST{i}"])
