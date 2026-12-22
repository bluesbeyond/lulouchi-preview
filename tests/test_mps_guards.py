"""Synthetic prepared runs with CPU-only stand-ins for MPS and the remote rank."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from lulouchi import train_memory
from lulouchi.core import job
from lulouchi.core.balance import Balance, balance_settings
from lulouchi.core.job import probe
from lulouchi.core.probe_policy import POLICY
from lulouchi.fixed_training import ProbeCeilingExceeded, Replica, ResourceGuardError, _initial_memory
from lulouchi.prepare.session import current_probe
from tests.test_rank_balance import update


class ProbeGuards(unittest.TestCase):
    def test_soft_margin_and_hard_quota_have_different_jobs(self):
        with (
            patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="1"),
            patch.object(train_memory, "counters") as vm,
            patch.object(train_memory.torch, "mps") as mps,
        ):
            vm.return_value.read.side_effect = lambda: dict(
                host="fixture", physical_bytes=1000, physical_free_bytes=450, physical_free_fraction=.45,
                inactive_bytes=350, pressure=1)
            mps.driver_allocated_memory.return_value = 0
            mps.current_allocated_memory.return_value = 0
            mps.recommended_max_memory.return_value = 1000
            row = _initial_memory(dict(physical_memory_target=.60))
            self.assertEqual(row["physical_margin_bytes"], 50)
            self.assertEqual(row["allocator_budget_bytes"], 250)
            limited = _initial_memory(dict(physical_memory_target=.60, mps_limit_bytes=100))
            self.assertEqual(limited["allocator_budget_bytes"], 100)
            self.assertEqual(_initial_memory({})["allocator_budget_bytes"], 250)

    def test_soft_crossing_never_masks_a_later_hard_stop(self):
        soft = dict(physical_free_fraction=.37, pressure=1, vm_pages=dict(Swapouts=0, Swapins=0))
        node = SimpleNamespace(identity={"host": "fixture"}, base=soft, physical_memory_target=.6,
                               dynamic_balance=True, probe_only=True)
        with self.assertRaises(ProbeCeilingExceeded):
            Replica.check_physical(node, [soft], "probe")
        for change in (dict(pressure=4), dict(physical_free_fraction=.20), dict(boot_id="changed"),
                       dict(vm_pages=dict(Swapouts=0, Swapins=1))):
            hard = dict(soft, **change)
            for readings in ([soft, hard], [hard, soft]):
                with self.subTest(change=change), self.assertRaises(ResourceGuardError) as exc:
                    Replica.check_physical(node, readings, "probe")
                self.assertNotIsInstance(exc.exception, ProbeCeilingExceeded)

    def test_metal_failure_wins_over_a_reversible_rejection(self):
        cfg = dict(probe_policy=POLICY, initial_shards=[8], initial_micro=[4], probe={},
                   micro_limits={"one": 8})
        group = Mock(members=[{"samples": 128}], shards=[8], micro=[4])
        group.local.model.state_dict.return_value = {}
        group.backward.side_effect = ProbeCeilingExceeded("soft", ranks=(0,))
        detect = Mock(return_value="worker.log")
        with self.assertRaisesRegex(RuntimeError, "Metal command buffer failure"):
            probe(group, cfg, Mock(), detect)
        detect.assert_called_once_with()

        detect.reset_mock()
        detect.return_value = None
        group.backward.side_effect = None
        group.backward.return_value = {"ranks": [{}]}
        with patch.object(job.torch, "mps"):
            job.update(group, Mock(), detect)
        detect.assert_called_once_with()

    def test_shared_baseline_is_no_longer_safe(self):
        cfg = dict(probe_policy=POLICY, initial_shards=[8, 8], initial_micro=[4, 4], probe={},
                   physical_memory_target=.60, micro_limits={"one": 8, "two": 8})
        self.assertFalse(current_probe(None, cfg, {"probe_policy": "rank-service-v3"}))
        group = Mock(members=[{"samples": 128}])
        group.local.model.state_dict.return_value = {}
        for failure in ("physical", "both", "missing_budget", "oom"):
            def fake(*_):
                _, micro, _ = group.configure.call_args.args
                row = update(1)
                for rank, size in zip(row["ranks"], micro):
                    rank.update(physical_calls=[size] * (8 // size), system_peak_bytes=100)
                if micro == [4, 2]:
                    if failure == "physical":
                        raise ProbeCeilingExceeded("peer limit", ranks=(1,))
                    if failure == "oom":
                        raise RuntimeError("MPS out of memory")
                    for rank in row["ranks"]:
                        rank["peak_driver_bytes"] = 500
                    if failure == "missing_budget":
                        del row["ranks"][1]["memory"]["allocator_budget_bytes"]
                return row

            log = Mock()
            error, pattern = {"missing_budget": (RuntimeError, "Incomplete MPS budget on rank 1"),
                              "oom": (RuntimeError, "MPS out of memory")}.get(failure, (ValueError, "reference"))
            with self.subTest(failure=failure), patch("lulouchi.core.job.update", side_effect=fake), \
                    self.assertRaisesRegex(error, pattern):
                probe(group, cfg, log, lambda: None)
            if failure == "both":
                rejections = [c.args[1] for c in log.append.call_args_list if c.args[0] == "probe-rejection"]
                self.assertEqual(rejections[0]["ranks"], [0, 1])


class FitGuards(unittest.TestCase):
    @staticmethod
    def delayed(i):
        row = update(i)
        row["ranks"][1]["gradient_delivery_s"] = .55
        row["delivery_spread_s"] = .2
        return row

    def test_receiving_rank_needs_a_clean_window(self):
        for failure in ("hot", "unknown", "quota", "physical", "missing"):
            policy = Balance(balance_settings(True), .6, [8, 8], [3, 2])
            for step in range(1, 6):
                row = self.delayed(step)
                rank = row["ranks"][0]
                if step == 2:
                    if failure == "hot":
                        rank["thermal"] = "fair"
                    elif failure == "unknown":
                        del rank["thermal"]
                    elif failure == "quota":
                        rank["peak_driver_bytes"] = 490
                    elif failure == "physical":
                        rank["memory"]["physical_free_fraction"] = .401
                    else:
                        del rank["memory"]["allocator_budget_bytes"]
                events = policy.observe(row, allow_change=True)
            with self.subTest(failure=failure):
                self.assertEqual(events, [])
                self.assertEqual(policy.shards, [8, 8])

    def test_faster_arrival_cannot_override_a_receiver_warning(self):
        for failure in ("quota", "thermal"):
            policy = Balance(balance_settings(True), .6, [8, 8], [3, 2])
            for step in range(1, 6):
                policy.observe(self.delayed(step), allow_change=True)
            self.assertEqual(policy.shards, [9, 7])
            row = update(6, seconds=.8)
            if failure == "quota":
                row["ranks"][0]["peak_driver_bytes"] = 500
            else:
                row["ranks"][0]["thermal"] = "fair"
            events = policy.observe(row, allow_change=True)
            self.assertEqual(events[-1]["action"], "rollback")
            self.assertEqual(policy.shards, [8, 8])

    def test_high_target_leaves_a_warning_band_and_shrinks_in_place(self):
        policy = Balance(balance_settings(True), .77, [8, 8], [3, 2])
        for step in range(1, 6):
            row = update(step, used=(.5, .76), driver=(490, 100))
            events = policy.observe(row, allow_change=True)
        self.assertEqual(events[0]["line"], .75)
        self.assertEqual(events[-1]["reason"], "memory")
        self.assertEqual(policy.shards, [8, 8])
        self.assertEqual(policy.micros, [3, 1])
