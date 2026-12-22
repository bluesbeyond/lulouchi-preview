"""Synthetic per-rank sweeps and fit windows. No hardware access."""
import unittest
from unittest.mock import Mock, patch

from lulouchi.core.balance import Balance, balance_settings
from lulouchi.core.job import staged_probe
from lulouchi.core.probe_policy import choose_layout, choose_micros, rank_profiles
from lulouchi.fixed_training import ProbeCeilingExceeded


def update(i, *, used=(.45, .44), pressure=(1, 1), compute=(.2, .2),
           driver=(100, 100), traffic=(2000, 3000), seconds=1., busy=(50., 50.)):
    ranks = []
    for j in range(2):
        item = dict(at=i, physical_bytes=10000, physical_free_fraction=1 - used[j],
                    physical_free_bytes=int(10000*(1-used[j])), process_bytes=200,
                    allocator_budget_bytes=500, tensor_bytes=10, driver_bytes=70,
                    pressure=pressure[j])
        ranks.append(dict(count=8, memory=item, thermal="nominal", gradient_delivery_s=.35,
                          samples=[dict(item, gpu_pct=busy[j])],
                          peak_driver_bytes=driver[j], peak_tensor_bytes=80, loader_wait_s=.01,
                          mps_forward_s=compute[j]/2, mps_backward_s=compute[j]/2,
                          bandwidth=dict(duration_s=.5, dram_bytes=traffic[j])))
    return dict(ranks=ranks, step_s=seconds, sync_wait_s=.001, delivery_spread_s=.001)


def trial(i, micros, **measurements):
    rows = [update(j, **measurements) for j in range(3)]
    return dict(shards=[8, 8], microbatches=micros, rank_profiles=rank_profiles([rows]),
                phase="micro", trial=i, images_s=16., max_physical_used_fraction=[.5, .5],
                rank_wait_s=[.01, .01], root_wait_s=.01)


class RankProbeTests(unittest.TestCase):
    def test_bandwidth_units_and_mps_peaks_are_separate(self):
        rows = [update(i) for i in range(3)]
        for r in rows:
            r["ranks"][0]["bandwidth"] = dict(duration_s=.5, dram_high_residency=.4)
        rows[1]["ranks"][0]["samples"][0].update(driver_bytes=150)
        a,b = rank_profiles([rows])
        self.assertAlmostEqual(a["dram_high_residency"], .4)
        self.assertIsNone(a["dram_bytes_s"])
        self.assertEqual(b["dram_bytes_s"], 6000)
        self.assertEqual(b["dram_bytes_per_image"], 375)
        self.assertEqual(a["peak_driver_bytes"], 150)
        self.assertEqual(a["peak_tensor_bytes"], 80)
        self.assertEqual(a["driver_fraction"], .30)
        self.assertAlmostEqual(a["mps_seconds_per_image"], .025)
        rows[1]["ranks"][0]["bandwidth"] = {}
        self.assertIsNone(rank_profiles([rows])[0]["dram_high_residency"])

    def test_duplicate_and_missing_intervals_cannot_manufacture_coverage(self):
        a = update(1)
        rank = a["ranks"][0]
        rank.pop("bandwidth")
        rank.update(probe_started=0., probe_finished=2.,
                    samples=[dict(interval_start=0., interval_end=1., dram_bytes=100)] * 2)
        self.assertIsNone(rank_profiles([[a]])[0]["dram_bytes_per_image"])
        rank["samples"] = [dict(interval_start=0., interval_end=2., dram_bytes=100)]
        b = update(2)
        b["ranks"][0].pop("bandwidth")
        b["ranks"][0].update(probe_started=3., probe_finished=3.5, samples=[])
        self.assertIsNone(rank_profiles([[a], [b]])[0]["dram_bytes_per_image"])

    def test_choose_different_rank_optima_without_rewarding_gpu_busy(self):
        base = trial(1, [2, 2])
        wider = trial(2, [4, 2], compute=(.199, .2), driver=(200, 100), busy=(100., 50.))
        worker = trial(3, [2, 4], compute=(.2, .17), driver=(100, 140))
        cheaper = trial(4, [2, 6], compute=(.2, .171), driver=(100, 140), traffic=(2000, 2000))
        sizes, decisions = choose_micros([base, wider, worker, cheaper], .01)
        self.assertEqual(sizes, [2, 6])
        self.assertEqual(decisions[0]["measured_sizes"], [2, 4])
        self.assertEqual(decisions[1]["near_sizes"], [4, 6])

    def test_no_walk_down_a_chain_of_pairwise_ties(self):
        options = [trial(i, [i, 2], compute=(.2+.0018*(i-1), .2), driver=(150-i, 100))
                   for i in range(1, 6)]
        self.assertEqual(choose_micros(options, .01)[0], [2, 2])

    def test_full_receipt_gap_breaks_a_tie_subject_to_driver_limit(self):
        base = dict(trial(1, [2, 2]), phase="shard", arrival_gap_s=.1, ready_wait_s=[0., 0.])
        other = dict(trial(2, [4, 4], driver=(200, 200)), phase="shard",
                     ready_wait_s=[0., .3], arrival_gap_s=.01, images_s=15.95)
        self.assertEqual(choose_layout([base, other], .6, 0)["trial"], 2)
        other["images_s"] = 20.
        self.assertEqual(choose_layout([base, other], .6, 0)["trial"], 2)
        other["rank_profiles"][1]["driver_fraction"] = 1.
        self.assertEqual(choose_layout([base, other], .6, 0)["trial"], 1)

    def test_reuse_measured_split_when_local_fastest_delivers_farther_apart(self):
        options = [trial(1, [2, 2]), trial(2, [4, 2], compute=(.15, .2)),
                   trial(3, [2, 5], compute=(.2, .14))]
        for item, gap, rate in zip(options, [.2, .003, .09], [10., 16., 13.]):
            item.update(arrival_gap_s=gap, images_s=rate)
        def measure(candidate, number, phase):
            self.assertEqual(candidate["microbatches"], [4, 5])
            return dict(trial(number, [4, 5]), phase=phase, images_s=16.05, arrival_gap_s=.02), []
        cfg = dict(initial_shards=[8, 8], physical_memory_target=.6, probe={})
        run = Mock(side_effect=measure)
        with patch("lulouchi.core.job.refine", return_value=None):
            result = staged_probe(cfg, [], [(x, []) for x in options], 3, run, Mock())
        run.assert_called_once()
        self.assertEqual(result["microbatches"], [4, 2])
        self.assertEqual(result["origin"], "measured_reference")

    def test_combined_peak_rechecks_only_the_over_limit_rank(self):
        options = [trial(1, [2, 2]), trial(2, [4, 2], compute=(.15, .2)),
                   trial(3, [2, 5], compute=(.2, .14))]
        calls = []
        def measure(candidate, number, phase):
            sizes = candidate["microbatches"]
            calls.append(sizes)
            if sizes == [4, 5]:
                raise ProbeCeilingExceeded("worker limit", ranks=(1,))
            return dict(trial(number, sizes), phase=phase), []
        cfg = dict(initial_shards=[8, 8], physical_memory_target=.6, probe={})
        with patch("lulouchi.core.job.refine", return_value=None):
            result = staged_probe(cfg, [], [(x, []) for x in options], 3, measure, Mock())
        self.assertEqual(calls, [[4, 5], [4, 2]])
        self.assertEqual(result["microbatches"], [4, 2])
        self.assertEqual(result["micro_selection"][1]["measured_sizes"], [2])


class IndependentFitTests(unittest.TestCase):
    def setUp(self):
        self.policy = Balance(balance_settings(True), .6, [8, 8], [3, 2], qualified=[5, 3])
        self.step = 0

    def run_steps(self, n=5, **kwargs):
        for _ in range(n):
            self.step += 1
            events = self.policy.observe(update(self.step, **kwargs), allow_change=True)
        return events

    def test_worker_ready_first_but_payload_last_moves_work_to_controller(self):
        for i in range(1, 6):
            item = update(i)
            item["ranks"][1].update(gradient_ready_s=.20, gradient_delivery_s=.50)
            item.update(sync_wait_s=.15, delivery_spread_s=.15)
            events = self.policy.observe(item, allow_change=True)
        self.assertEqual(events[-1]["donor"], 1)
        self.assertEqual(self.policy.shards, [9, 7])
        # Removing controller wait by moving the imbalance to the worker is no win.
        for i in range(6, 11):
            item = update(i)
            item["ranks"][1].update(gradient_ready_s=.08, gradient_delivery_s=.10)
            item.update(sync_wait_s=0., delivery_spread_s=.25)
            events = self.policy.observe(item, allow_change=True)
        self.assertEqual(events[-1]["action"], "rollback")
        self.assertEqual(self.policy.shards, [8, 8])

    def test_local_plateau_does_not_cap_the_other_mac(self):
        self.assertEqual(self.run_steps()[-1]["next_microbatches"], [4, 2])
        self.assertEqual(self.run_steps(busy=(100, 20))[-1]["action"], "rollback")
        self.assertEqual(self.run_steps()[-1]["next_microbatches"], [3, 3])
        self.assertEqual(self.run_steps(compute=(.2, .17), seconds=.95)[-1]["action"], "accept")
        self.assertEqual(self.run_steps(), [])
        self.assertEqual(self.policy.micros, [3, 3])
        self.assertEqual(self.policy.shards, [8, 8])

    def test_budget_pin_and_local_target_do_not_hold_peer(self):
        self.assertEqual(self.run_steps(driver=(490, 100))[-1]["next_microbatches"], [3, 3])
        self.assertEqual(self.run_steps(used=(.62, .44), seconds=.9)[-1]["action"], "accept")
        self.assertEqual(self.policy.micros, [3, 3])

    def test_soft_spike_on_other_rank_does_not_reject_trial(self):
        self.run_steps()
        self.run_steps(1, used=(.45, .68), seconds=.9)
        self.assertEqual(self.run_steps(4, seconds=.9)[-1]["action"], "accept")
        self.assertEqual(self.policy.micros, [4, 2])

    def test_own_target_or_os_pressure_rolls_back_before_next_step(self):
        self.run_steps()
        self.assertEqual(self.run_steps(1, used=(.61, .44), seconds=.8)[-1]["action"], "rollback")
        self.assertEqual(self.policy.micros, [3, 2])
        self.run_steps()
        self.assertEqual(self.run_steps(1, pressure=(2, 1), seconds=.8)[-1]["action"], "rollback")

    def test_equal_step_speed_needs_real_efficiency_not_heavier_traffic(self):
        self.run_steps()
        self.assertEqual(self.run_steps(compute=(.15, .2), traffic=(4000, 3000))[-1]["action"], "rollback")

    def test_atomic_stale_guard_during_increase(self):
        self.run_steps()
        bad = update(6)
        bad["ranks"][1]["memory"]["at"] = 5
        with self.assertRaisesRegex(RuntimeError, "rank 1"):
            self.policy.observe(bad, allow_change=True)
        self.assertEqual(self.policy.last_samples, [5, 5])
        self.assertFalse(self.policy.rows)
