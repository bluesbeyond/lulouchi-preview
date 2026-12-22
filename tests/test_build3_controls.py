"""Release checks for the wheel CLI and native training receipts."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lulouchi.__main__ import main
from lulouchi.misc.layout_audit import compare, layouts
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.prepare.session import current_probe, dispatch
from lulouchi.probe_capacity import margin, peak_record
from lulouchi.reports import inspect_run as reader


class Controls(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_no_plan_has_safe_rejection_json_html_and_nonzero_exit(self):
        db = MetricsLog(self.root / "training.sqlite3")
        (self.root / "session.json").write_text('{"names":["a","b","c"]}')
        worst = dict(at=5, physical_bytes=1000, physical_free_fraction=.33, physical_free_bytes=330)
        evidence = peak_record(dict(physical_free_bytes=407), worst, .6, "update")
        self.assertEqual((evidence["over_bytes"], evidence["growth_bytes"]), (70, 77))
        for i in range(6):
            db.append("probe-rejection", dict(reason="private peer", ranks=[2], trial=i+1, evidence=[evidence]))
        db.append("state", dict(phase="failed", failure_kind="resource"))
        out = StringIO()
        with self.assertRaises(SystemExit) as exc, redirect_stdout(out):
            main(["inspect", "probe", str(self.root), "--require-complete", "--expect-nodes", "3",
                  "--html", str(self.root / "report.html")])
        self.assertEqual(exc.exception.code, 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["status"], "no_plan")
        self.assertEqual(len(result["rejections"]), 6)
        self.assertNotIn("private peer", out.getvalue())
        self.assertIn("No usable plan", (self.root / "report.html").read_text())

    def test_timeout_with_selection_cannot_qualify_or_reuse_stale_plan(self):
        state = self.root / "state"
        state.mkdir()
        project = SimpleNamespace(nodes=[{}], state=state, path=self.root / "job.json", cfg={"training": {}})
        folder = self.root / "run"

        def launch(*args):
            MetricsLog(folder / "training.sqlite3").append("probe-timeout", dict(complete_layouts=5))
            (folder / "selection.json").write_text("{}")
            return SimpleNamespace(returncode=0), 1

        def watch(config, state, run):
            (state / "latest-probe.json").write_text(json.dumps(dict(run=str(run))))

        with patch("lulouchi.prepare.session.configuration", return_value={}), \
                patch("lulouchi.prepare.session.watch", watch), patch("lulouchi.prepare.session.launch", launch), \
                self.assertRaisesRegex(ValueError, "partial"):
            dispatch(project, "probe", folder)
        self.assertFalse(current_probe(project, {}, dict(probe_run="old")))
        self.assertEqual(json.loads((folder / "probe-result.json").read_text())["status"], "partial")
        db = MetricsLog(self.root / "training.sqlite3")
        db.append("probe-rejection", dict(reason="previous_ceiling"))
        self.assertEqual(reader.probe_status(self.root, True)["status"], "complete_with_rejections")

    def test_preflight_margin_is_not_admission(self):
        item = margin(10000, 4086, .6, 120)
        self.assertEqual(item["remaining_bytes"], 86)
        self.assertEqual(item["estimated_shortfall_bytes"], 34)
        self.assertFalse(item["capacity_confirmed"])
        self.assertLess(margin(10000, 2000, .8)["remaining_bytes"], 0)

    def test_bad_wheel_stops_before_sync(self):
        with patch("lulouchi.prepare.cli.Project") as project, redirect_stderr(StringIO()), \
                self.assertRaises(SystemExit):
            main(["prepare", "all", "case.json", "--wheel", "bad.whl"])
        project.assert_not_called()

    def test_timed_export_and_missing_readings(self):
        path = self.root / "resources.sqlite3"
        db = MetricsLog(path)
        for second in range(15):
            with patch("time.time", return_value=second):
                db.append("resources", dict(nodes=[dict(role="controller", telemetry_state="pending",
                                                        host="private", cpu_pct=second)]))
        self.assertEqual(len(reader.resources(path)), 12)
        self.assertEqual(len(reader.resources(path, limit=None)), 15)
        rows = reader.resources(path, since="1970-01-01T00:00:05Z", until="1970-01-01T00:00:09Z")
        self.assertEqual([r["nodes"][0]["cpu_pct"] for r in rows], list(range(5, 9)))
        self.assertNotIn("private", str(rows))
        self.assertIn("gpu_pct", rows[0]["nodes"][0]["missing"])
        self.assertEqual(rows[0]["nodes"][0]["telemetry_state"], "pending")
        with self.assertRaises(ValueError):
            reader.resources(path, limit=0)

    def test_reversal_is_not_a_transport_recovery_or_admission(self):
        result = reader.membership([dict(phase="trial"), dict(phase="reverted", gain=-.0502)], 768)
        self.assertTrue(result["measured_trial_reverted"])
        self.assertFalse(result["transport_retry_committed"] or result["admitted"])
        sequence = [dict(phase=phase) for phase in ("admitted", "removed", "admitted")]
        sequence.append(dict(phase="reverted", failure="disconnect", next_sample=40, retry_samples=8))
        self.assertFalse(reader.membership(sequence, 40)["transport_retry_committed"])
        self.assertTrue(reader.membership(sequence, 48)["readmitted"])
        self.assertTrue(reader.membership(sequence, 48)["transport_retry_committed"])

    def test_interrupt_scope(self):
        err = StringIO()
        with patch("lulouchi.monitor.serve", side_effect=KeyboardInterrupt), redirect_stderr(err):
            main(["monitor", "pool.toml"])
        self.assertIn("Monitor stopped", err.getvalue())
        with patch("lulouchi.__main__.discover", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            main(["discover"])

    def test_topologies_require_same_serial_states_and_inputs(self):
        runs = []
        for shards in ([8], [5, 3], [4, 3, 1]):
            run = self.root / str(len(shards))
            run.mkdir()
            runs.append(run)
            controls = []
            for mode in ("training", "frozen"):
                for name, split, micro in layouts(dict(shards=shards, microbatches=shards)):
                    calls = [[min(w, n-i) for i in range(0, n, w)] for w, n in zip(micro, split)]
                    controls.append(dict(bn=mode, layout=name, calls=calls, denominator=sum(split), updates=1,
                                         sample_start=121 if name=="tail" else 0, sample_stop=128 if name=="tail" else 8,
                                         inputs_sha256="ordered", serial_state_sha256={"bn":"hash"}, passed=True,
                                         inputs_calls_denominator_match=True, serial_loss=1.))
            report = dict(nodes=len(shards), seed=197, initial_model="model", manifest="manifest",
                          atol=1e-6, rtol=1e-5, checks=controls, passed=True)
            (run / "audit.json").write_text(json.dumps(report))
        self.assertTrue(reader.compare_layouts(runs)["matched"])
        controls[-1]["serial_state_sha256"]["bn"] = "changed"
        (run / "audit.json").write_text(json.dumps(report))
        self.assertFalse(reader.compare_layouts(runs)["matched"])

    def test_order_tail_and_distinct_state_failures(self):
        for shards in ([8], [5,3], [4,3,1]):
            for name, split, micro in list(layouts(dict(shards=shards, microbatches=shards)))[1:]:
                calls = [min(w, n-i) for w, n in zip(micro, split) for i in range(0, n, w)]
                self.assertEqual(calls, [2,2,2,1 if name == "tail" else 2])
        x = torch.tensor([1., -1.])
        self.assertFalse(compare(x, x.flip(0))["passed"])
        self.assertFalse(compare((x, torch.tensor(1)), (x, torch.tensor(2)))["passed"])
        self.assertTrue(compare(x, x + 1e-7)["passed"])
        with self.assertRaises(ValueError):
            compare(x, x * float("nan"))
