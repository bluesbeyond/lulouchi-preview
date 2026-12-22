"""Run the three-Mac user commands without touching the network or the GPU."""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
import os
import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lulouchi.__main__ import main
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.reports import inspect_run


@contextmanager
def chdir(path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


class WheelCommands(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder.name)
        self.root = Path.cwd()
        self.images = self.root / "images"
        leaf = self.images / "00001_class"
        leaf.mkdir(parents=True)
        for i in range(130):
            (leaf / f"{i:03}.jpg").write_bytes(bytes([i]))

    def cli(self, *argv, code=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                main(list(map(str, argv)))
            except SystemExit as exc:
                self.assertEqual(exc.code, code, stderr.getvalue())
            else:
                self.assertEqual(code, 0, stdout.getvalue())
        return stdout.getvalue() if not code else stderr.getvalue()

    def pool(self):
        self.cli("pool", "write", "pool.toml", "--worker", "east", "test@192.0.2.2",
                 "192.0.2.1", "/opt/bin/python", "--worker", "west", "test@192.0.2.3",
                 "192.0.2.1", "/opt/bin/python")

    def test_cli_to_three_macs_without_checkout_or_external_command(self):
        self.pool()
        with patch("subprocess.run", side_effect=AssertionError("external process")):
            self.cli("prepare", "init", "demo", "--pool", "pool.toml", "--images", self.images,
                     "--workspace", self.root / "objects", "--audit-numerics")
        with chdir("demo"):
            self.assertEqual(len(Path("prefix-sha256.txt").read_text().splitlines()), 128)
            self.assertTrue(Path("workload/model.py").is_file())
            for n, label in enumerate(("single", "pair", "three")):
                config = json.loads(Path(f"job-{label}.json").read_text())
                names = [w["name"] for w in config["cluster"]["workers"]]
                self.assertEqual(names, ["east", "west"][:n])
                self.assertEqual(config["probe"]["seconds"], 240 if n == 2 else 120)
                self.assertTrue(config["training"]["audit_numerics"])
                self.assertTrue(config["training"]["require_native_mps"])
                self.assertEqual(sum(config["training"]["shards"]), 8)
                self.assertNotIn("preflight", config["training"])
                self.cli("prepare", "epoch", "--topology", label, "--images", self.images)
                full = json.loads(Path(f"job-epoch-{label}.json").read_text())
                self.assertEqual(full["probe"]["seconds"], 600)
                self.assertEqual(full["training"]["physical_memory_target"], .60)
                self.assertEqual(full["training"]["mps_cleanup"], "pressure")
                self.assertNotIn("audit_numerics", full["training"])
                self.assertNotIn("dynamic_balance", full["training"])
                for plan in [full["training"], *full["probe"]["candidates"]]:
                    self.assertEqual(sum(plan["shards"]), 1280)
                    self.assertEqual(len(plan["microbatches"]), n + 1)
            self.cli("prepare", "epoch", "--topology", "three", "--images", self.images, code=1)
        self.cli("prepare", "init", "demo", "--images", self.images, code=1)

    def test_declines_duplicate_addresses_and_linked_data(self):
        Path("link").symlink_to(self.images)
        self.cli("prepare", "init", "demo", "--images", "link", code=1)
        self.cli("pool", "write", "bad.toml", "--worker", "other", "u@192.0.2.1",
                 "192.0.2.1", "/opt/bin/python")
        self.cli("prepare", "init", "demo", "--pool", "bad.toml", "--images", self.images, code=1)
        self.assertFalse(Path("demo").exists())

    def test_budget_cutoff_reports_partial_and_fails_strict_check(self):
        with patch.object(inspect_run, "probe", return_value={"partial": True, "nodes": 3}):
            self.assertTrue(json.loads(self.cli("inspect", "probe", "."))["partial"])
            self.assertIn("Partial probe", self.cli("inspect", "probe", ".", "--require-complete", code=1))

    def test_three_mac_manual_commands_parse_without_helpers(self):
        with patch.object(argparse.ArgumentParser, "parse_args", autospec=True, side_effect=SystemExit(0)) as parse:
            self.cli("--help")
        parser = parse.call_args.args[0]
        docs = Path(__file__).resolve().parents[1] / "docs"
        checked = 0
        for path in (docs / "three-mac-acceptance/README.md", docs / "manual/07-three-macs.md"):
            for block in re.findall(r"~~~sh\n(.*?)\n~~~", path.read_text(), re.S):
                self.assertNotIn("--purge off", block)
                self.assertNotIn("examples/", block)
                for line in block.splitlines():
                    words = shlex.split(line, comments=True)
                    if not words:
                        continue
                    if words[0] == "python":
                        self.assertEqual(words[1:3], ["-m", "pip"])
                    if words[:2] == ["/usr/bin/time", "-p"]:
                        words = words[2:]
                    if words == ["lulouchi", "--version"]:
                        continue
                    if words[0] == "lulouchi":
                        parser.parse_args(words[1:words.index(">") if ">" in words else None])
                        checked += 1
        self.assertGreaterEqual(checked, 40)

    def test_local_observer_scope(self):
        self.pool()
        Path("review.json").write_text(json.dumps({"west": []}))
        self.cli("prepare", "init", "case", "--images", self.images, "--pool", "pool.toml",
                 "--observers", "review.json")
        for label, expected in (("pair", {}), ("three", {"west": []})):
            job = json.loads(Path(f"case/job-{label}.json").read_text())
            self.assertEqual(job["training"]["preflight"], dict(observer_commands=expected))

    def test_auto_evidence_includes_initial_and_final_without_host_or_processes(self):
        sample = dict(physical_free_bytes=40, inactive_bytes=19, speculative_bytes=2, processes=["sensitive"])
        node = dict(host="confidential", ready=True, physical_bytes=100, samples=[sample])
        auto = dict(mode="auto", attempted=True, before=sample, after=sample, status="permission_denied")
        Path("preflight.json").write_text(json.dumps(dict(
            ready=True, previous_window=[dict(node, disk_cache=auto)],
            nodes=[dict(node, disk_cache=dict(mode="off", status="disabled"))])))
        output = self.cli("inspect", "preflight", ".")
        self.assertNotIn("confidential", output)
        self.assertNotIn("sensitive", output)
        initial, final = json.loads(output)["readings"]
        self.assertTrue(initial["attempted"])
        self.assertEqual(initial["before"]["inactive_bytes"], 19)
        self.assertEqual(final["minimum_free_fraction"], .40)
        self.assertFalse(final["attempted"])

    def test_committed_positions_and_checkpoint_integrity(self):
        log = MetricsLog("training.sqlite3")
        log.append("setup", dict(members=[dict(samples=8)] * 3))
        ranks = [dict(count=4, sample_start=0, sample_stop=4, physical_calls=[2, 2]),
                 dict(count=3, sample_start=4, sample_stop=7, physical_calls=[2, 1]),
                 dict(count=1, sample_start=7, sample_stop=8, physical_calls=[1])]
        log.append("steps", dict(step=1, step_s=1., images=8, sample_start=0, sample_stop=8,
                                 loss_units=8, shards=[4, 3, 1], micro=[2, 2, 1], ranks=ranks))
        log.append("state", dict(phase="complete"))
        Path("session.json").write_text(json.dumps(dict(plan=dict(shards=[4, 3, 1]))))
        root = Path("fit-checkpoints")
        root.mkdir()
        slot = root / "checkpoint-1.pt"
        slot.write_bytes(b"test")
        Path("last.pt").write_bytes(slot.read_bytes())
        latest = dict(slot=1, step=1, cursor=8, sha256=inspect_run.digest(slot))
        (root / "checkpoints.json").write_text(json.dumps(dict(generations=[latest])))
        argv = ["inspect", "fixed", ".", "--expect-updates", "1", "--expect-samples", "8"]
        self.assertEqual(json.loads(self.cli(*argv, "--expect-nodes", "3"))["rank_samples"], [4, 3, 1])
        self.cli(*argv, "--expect-nodes", "2", code=1)
        session = Path("session.json")
        saved = session.read_text()
        session.write_text(json.dumps(dict(require_native_mps=True, plan=dict(shards=[4, 3, 1]))))
        self.assertIn("native MPS", self.cli(*argv, code=1))
        session.write_text(saved)
        slot.write_bytes(b"corrupted")
        self.assertIn("digest", self.cli(*argv, code=1))

    def test_unqualified_or_partial_probe_cannot_create_membership(self):
        with patch("lulouchi.prepare.project.Project") as project, \
             patch("lulouchi.prepare.session.configuration") as config, \
             patch("lulouchi.prepare.qualification.reusable", return_value=False):
            config.return_value = dict(names=["local","one","two"], identity="id")
            plan = dict(identity="id", qualification={"model": "fresh"})
            project.return_value.record_for.return_value = plan
            self.assertIn("Repeat", self.cli("prepare", "elastic", code=1))
            plan["shard_probe"] = dict(timed_out=True)
            self.assertIn("Repeat", self.cli("prepare", "elastic", code=1))
            self.assertFalse(Path("job-elastic.json").exists())

    def test_qualified_plan_preserves_worker_names(self):
        def config(path):
            names = ["local", "east", "west"][:2 if path == "job-pair.json" else 3]
            return dict(names=names, identity="id", peers=[dict(name=n) for n in names[1:]],
                        seed=197, env_key="env", code_digest="code", manifest="data", initial_shards=[4,3,1])
        def plan(path):
            names = config(path)["names"]
            widths = [5,3] if len(names) == 2 else [4,3,1]
            return dict(identity="id", shards=widths, microbatches=[1]*len(names),
                        qualification=dict(devices={n:n for n in names}, initial_model="model"))
        with patch("lulouchi.prepare.project.Project") as project, \
             patch("lulouchi.prepare.session.configuration", side_effect=lambda p: config(p.path)), \
             patch("lulouchi.prepare.qualification.reusable", return_value=True):
            from types import SimpleNamespace
            project.side_effect = lambda path: SimpleNamespace(
                path=path, state=Path(".state"), cfg={"training": {}}, record_for=lambda _: plan(path))
            self.cli("prepare", "elastic")
        elastic = json.loads(Path("job-elastic.json").read_text())
        self.assertEqual(elastic["elastic"]["candidate"], "west")
        self.assertEqual(elastic["elastic"]["initial_workers"], ["east"])
        self.assertEqual(elastic["plan"]["shards"], [5,3])
