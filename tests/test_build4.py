"""Independent synthetic receipts. No network, privileged cache actions or pressure."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lulouchi import __version__, __build__
from lulouchi.core import job
from lulouchi.core.balance import Balance, balance_settings
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.prepare import session
from lulouchi.probe_capacity import margin
from lulouchi.reports import inspect_run, epoch_receipt
from lulouchi.train_preflight import check


def reading(free=38, status="permission_denied"):
    size = 2**30
    sample = dict(physical_free_bytes=free*size, swapins=0, swapouts=0,
                  inactive_bytes=42*size, speculative_bytes=2*size)
    return dict(ready=True, reasons=[], host="private", physical_bytes=100*size,
                samples=[sample, sample.copy()], disk_cache=dict(mode="auto", status=status))


class Receipts(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = MetricsLog(self.root / "training.sqlite3")
        (self.root / "session.json").write_text('{"names":["local"]}')

    def windows(self, last):
        with patch("lulouchi.train_preflight.read_config", return_value={"cluster": {"workers": []}}), \
             patch("subprocess.check_output", side_effect=[json.dumps(reading()), json.dumps(last)]) as calls:
            report = check("pool", output=self.root / "preflight.json", physical_target=.6, for_probe=True)
        self.assertEqual(calls.call_count, 2)
        self.assertIn('"purge": "off"', calls.call_args.args[0][-1])
        return report

    def test_healthy_but_insufficient_no_plan_on_every_surface(self):
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.windows(reading(status="disabled"))
        self.assertIn("shortfall=2.00 GiB", stderr.getvalue())
        checkup = inspect_run.preflight(self.root)
        self.assertTrue(checkup["ready"])
        self.assertEqual(checkup["reserve_status"], "shortfall")
        result = inspect_run.probe(self.root)
        self.assertEqual(result["status"], "no_plan")
        self.assertEqual(result["shortfall_ranks"], [0])
        self.assertFalse(result["plan_qualified"])
        self.assertIn("fresh", result["retry"])
        html = inspect_run.probe_html(result)
        for term in ("permission_denied", "2.00 GiB", "Rank 0", "shortfall"):
            self.assertIn(term, html)
        self.assertNotIn("private", html)

    def test_blocked_process_is_not_a_capacity_rejection(self):
        idle = reading(63, "headroom")
        blocked = reading(54, "busy")
        blocked.update(ready=False, reasons=["PID 34567 Python private.py present during sampling"])
        blocked["probe_margin"] = margin(blocked["physical_bytes"], 54*2**30, .6)
        (self.root / "preflight.json").write_text(json.dumps(dict(ready=False, nodes=[idle, blocked])))
        report = inspect_run.probe(self.root)
        self.assertEqual(report["preflight"]["blocked_ranks"], [1])
        self.assertEqual(report["preflight"]["process_ranks"], [1])
        self.assertEqual(report["shortfall_ranks"], [])
        self.assertEqual(report["rejections"], [])
        self.assertIn("process", report["retry"])
        self.assertNotIn("microbatch", report["retry"])
        html = inspect_run.probe_html(report)
        self.assertIn("Rank 1", html)
        self.assertIn("process", html)
        for value in ("private", "34567"):
            self.assertNotIn(value, json.dumps(report) + html)

    def test_failed_node_without_cache_sample_does_not_imply_process_or_memory(self):
        node = dict(ready=False, reasons=["TimeoutExpired"])
        (self.root / "preflight.json").write_text(json.dumps(dict(ready=False, nodes=[node])))
        result = inspect_run.probe(self.root)
        self.assertEqual(result["preflight"]["blocked_ranks"], [0])
        self.assertEqual(result["preflight"]["process_ranks"], [])
        self.assertIn("preflight", result["retry"])
        self.assertNotIn("microbatch", result["retry"])

    def test_no_probe_work_when_shortfall_persists(self):
        data = self.windows(reading(status="disabled"))
        cfg = dict(peers=[], probe=dict(seconds=120), physical_memory_target=.6)
        with patch("lulouchi.train_preflight.check", return_value=data), \
             patch.object(job, "ActiveGroup") as group, self.assertRaisesRegex(job.ProbeCapacityError, "reserve"):
            job._run("probe", self.root, cfg)
        group.assert_not_called()
        result = inspect_run.probe(self.root)
        self.assertEqual(result["rejections"], [])
        self.assertEqual(result["last_progress"]["completed_steps"], 0)
        self.assertEqual(result["last_progress"]["remaining_s"], 120)

    def test_recovered_margin_does_not_grant_plan(self):
        data = self.windows(reading(50, "disabled"))
        self.assertTrue(data["ready"])
        report = inspect_run.preflight(self.root)
        self.assertEqual(report["reserve_status"], "unconfirmed")
        self.assertEqual(len(report["readings"]), 2)
        self.assertFalse(inspect_run.probe(self.root)["plan_qualified"])

    def test_swap_change_on_resample_cannot_admit(self):
        last = reading(60)
        last["samples"][0]["swapouts"] = 1
        with self.assertRaisesRegex(RuntimeError, "swap"):
            self.windows(last)

    def test_historical_rejections_and_eta_survive(self):
        node = reading()
        node["probe_margin"] = margin(node["physical_bytes"], 38*2**30, .6)
        (self.root / "preflight.json").write_text(json.dumps(dict(ready=True, nodes=[node])))
        for i in range(6):
            self.db.append("probe-rejection", dict(trial=i+1, ranks=[0], evidence=[
                dict(kind="physical_ceiling", stage="before microbatch", over_bytes=3*2**30)]))
        self.db.append("state", dict(phase="failed", failure_kind="resource"))
        self.db.append("probe-progress", dict(completed_steps=0, remaining_s=115.5))
        html = inspect_run.probe_html(inspect_run.probe(self.root))
        for text in ("before microbatch", "115.5", "3.00 GiB", "permission_denied"):
            self.assertIn(text, html)
        self.assertEqual(html.count("before microbatch"), 6)

    def test_progress_forecast_is_advisory_and_excludes_skipped_steps(self):
        with patch.object(job.signal, "getitimer", return_value=(4.4, 0)):
            job._progress(self.db, "shard", completed_steps=30, elapsed_s=90, pending_steps=3)
        current = self.db.latest("probe-progress", 1)[0]
        self.assertEqual(current["eta_s"], 9)
        self.assertTrue(current["budget_at_risk"])
        self.assertEqual(current["remaining_s"], 4.4)

    def test_cleanup_tracks_signed_observations_and_missing(self):
        def event(free, driver):
            return dict(reason="physical_target", elapsed_s=.03,
                        before=dict(driver_bytes=10, physical_free_bytes=20),
                        after=dict(driver_bytes=driver, physical_free_bytes=free))
        report = epoch_receipt.cleanup_summary([dict(mps_cleanup=[
            event(19, 10), event(20, 11), event(21, 7), dict(reason="old", elapsed_s=.1)])])
        self.assertEqual(report["longest_no_driver_drop"], 2)
        self.assertEqual(report["observed_driver_drop_bytes"], 2)
        self.assertEqual(report["observed_free_change_bytes"], 0)
        self.assertEqual(report["missing_pairs"], 1)
        self.assertIsNone(report["net_benefit_bytes"])
        self.assertEqual(report["events"][0]["before"]["physical_free_bytes"], 20)
        self.assertIsNone(epoch_receipt.cleanup_summary([dict(mps_cleanup=[{}])])["observed_free_change_bytes"])

    def test_less_wait_alone_cannot_accept_wider_arrivals(self):
        planner = Balance(balance_settings(True), .60, [24, 16], [12, 8])
        initial = dict(high=[0, 0], step_seconds=1., arrival_gap=.5, coordinator_wait=.4)
        planner.trial = dict(shards=[24, 16], microbatches=[12, 8], donor=1, reason="wait", before=initial)
        planner.shards = [25, 15]
        result = planner._finish_trial(dict(initial, arrival_gap=.6, coordinator_wait=.2, step_seconds=1.05))
        self.assertEqual(result["action"], "rollback")
        self.assertEqual(result["decision_reasons"], ["arrival_gap_gain_below_gate", "step_time_regression"])
        self.assertEqual(result["next_shards"], [24, 16])
        self.assertEqual(result["tested_shards"], [25, 15])
        self.assertIn("reassess", result)

    def test_interrupt_hint_only_uses_verified_slot(self):
        from hashlib import sha256
        directory = self.root / "fit-checkpoints"
        directory.mkdir()
        item = dict(step=8, cursor=64, slot=0, sha256=sha256(b"intact").hexdigest())
        (directory / "checkpoints.json").write_text(json.dumps(dict(identity="x", generations=[
            dict(item, step=9, cursor=72, slot=1), item])))
        (directory / "checkpoint-0.pt").write_bytes(b"intact")
        self.assertEqual(session.interrupt_receipt(self.root, "x")["cursor"], 64)
        self.assertIsNone(session.interrupt_receipt(self.root, "other")["cursor"])

    def test_end_to_end_separates_failed_probe_and_unobserved_gaps(self):
        from lulouchi.prepare.timeline import summarize
        ledger = [dict(stage=k, start_s=t, end_s=t+duration, success=ok) for k,t,duration,ok in [
            ("sync", 100, 10, True), ("env", 111, 2, True), ("probe", 114, 5, False),
            ("sync", 130, 1, True), ("probe", 134, 6, True), ("fit", 140, 15, True)]]
        data = summarize(ledger)
        self.assertEqual(data["sync_to_fit_s"], 55)
        self.assertEqual(data["failed_probe_s"], 5)
        self.assertEqual(data["unattributed_gap_s"], 16)
        self.assertIsNone(summarize(ledger[1:]))
        self.assertIsNone(summarize(ledger[:-1]))

    def test_installed_version_matches_pair_chapter(self):
        chapter = Path(__file__).resolve().parents[1] / "docs/manual/10-pair-check.md"
        self.assertIn(f'("{__version__}", {__build__})', chapter.read_text())

    def test_timeout_cannot_recommend_a_partial_plan_on_resource_panel(self):
        from lulouchi.monitoring.probe import view
        self.db.append("probe-timeout", dict(seconds=31, complete_layouts=2))
        self.db.append("state", dict(action="probe", phase="complete"))
        plan = dict(shards=[5, 3], microbatches=[3, 2], shard_probe=dict(splits=[[5, 3]], timed_out=True))
        (self.root / "selection.json").write_text(json.dumps(plan))
        result = view(self.root / "session.json", self.root)
        self.assertTrue(result["budget_expired"])
        self.assertIsNone(result["recommendation"])
        self.assertEqual(result["phase"], "partial")
        from lulouchi.monitoring.training import view as managed_view
        managed = managed_view(self.root)
        self.assertEqual(managed["state"]["phase"], "partial")
        self.assertEqual(managed["plan"], {})

    def test_monitor_exposes_forecast_and_redacted_capacity_only(self):
        from lulouchi.monitoring.probe import view
        self.db.append("state", dict(action="probe", phase="running"))
        self.db.append("probe-progress", dict(stage="shard", budget_at_risk=True, eta_s=11,
                       pending_steps=5, eta_scope="queued_layouts", remaining_s=10, command="sensitive"))
        node = reading()
        node["probe_margin"] = margin(node["physical_bytes"], 38*2**30, .6)
        (self.root / "preflight.json").write_text(json.dumps(dict(ready=True, nodes=[node])))
        result = view(self.root / "session.json", self.root)
        self.assertEqual(result["progress"]["eta_s"], 11)
        self.assertTrue(result["progress"]["budget_at_risk"])
        self.assertEqual(result["reserve"][0]["shortfall_gib"], 2)
        self.assertNotIn("sensitive", str(result))
        self.assertNotIn("private", str(result))

    def test_no_plan_html_shows_exhausted_setup_budget(self):
        self.db.append("state", dict(action="probe", phase="failed", failure_kind="probe_budget"))
        self.db.append("probe-timeout", dict(seconds=1, complete_layouts=0))
        self.db.append("probe-progress", dict(stage="setup", budget_s=1))
        result = inspect_run.probe(self.root)
        html = inspect_run.probe_html(result)
        self.assertIn("budget_s=1", html)
        self.assertIn("remaining_s=0", html)
        self.assertFalse(result["plan_qualified"])

    def test_partial_timeline_and_repeated_sync(self):
        from types import SimpleNamespace
        from lulouchi.prepare.timeline import stage
        project = SimpleNamespace(identity="new", state=self.root)
        with stage(project, "sync", start=True):
            pass
        with self.assertRaisesRegex(RuntimeError, "budget"), stage(project, "probe"):
            raise RuntimeError("budget")
        with stage(project, "sync"):
            pass
        with stage(project, "probe"):
            pass
        with stage(project, "fit", run=self.root):
            pass
        events = json.loads((self.root / "timeline.json").read_text())["stages"]
        self.assertEqual([e["stage"] for e in events], ["sync", "probe", "sync", "probe", "fit"])
        self.assertFalse(events[1]["success"])

    def test_safety_rollback_does_not_claim_a_timing_failure(self):
        planner = Balance(balance_settings(True), .60, [24, 16], [12, 8])
        start = dict(high=[0, 0], arrival_gap=.5, step_seconds=1.)
        planner.trial = dict(shards=[24, 16], microbatches=[12, 8], donor=1, reason="wait", before=start)
        event = planner._finish_trial(start, unsafe=True)
        self.assertEqual(event["decision_reasons"], ["unsafe_growth"])

    def test_replay_first_optimizer_cold_start_precedes_live_window(self):
        from types import SimpleNamespace
        import torch
        from lulouchi.misc import replay_check as check

        class StopBeforeDevice(Exception):
            pass

        events = []
        def open_pool(model, *args, **kwargs):
            events.append("pool")
            raise StopBeforeDevice

        def setup(parameters, **kwargs):
            self.assertTrue(all(p.device.type == "cpu" and p.grad is None for p in parameters))
            events.append("setup")

        with patch.object(check, "restrict"), patch.object(check, "emit"), \
             patch.object(torch.optim, "AdamW", side_effect=setup), \
             patch("lulouchi.parallelize", side_effect=open_pool), self.assertRaises(StopBeforeDevice):
            check.run(SimpleNamespace(host="worker.invalid", python="/bin/python", bind_address=None))
        self.assertEqual(events, ["setup", "pool"])
