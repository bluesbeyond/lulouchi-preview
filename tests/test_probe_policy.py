"""Policy and prepared-probe regressions using recorded/synthetic counters only."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from lulouchi.core.job import probe, staged_probe
from lulouchi.core.plan import retune
from lulouchi.prepare.session import current_probe
from lulouchi.core.probe_policy import POLICY, choose_layout, choose_micros, micro_sweep, rank_profiles
from lulouchi.fixed_training import ProbeCeilingExceeded, Replica
from lulouchi.monitoring.probe_load import bandwidth_delta


def profile(rate, background=(.4, 1.1), **fields):
    return dict(service_images_s=rate, window_service_images_s=[rate,rate],
                background_cpu_iqr=background, peak_bytes=50, dram_bytes_per_image=None,
                dram_high_residency=None) | fields


def trial(micros, profiles):
    return dict(shards=[64,64], microbatches=micros, rank_profiles=profiles)


class PolicyTests(unittest.TestCase):
    def test_probe_reaches_each_one_call_limit_independently(self):
        sweep = micro_sweep([14, 10], [7, 5], [16, 10], [])
        self.assertEqual(sorted({a for a, b in sweep}), [4, 7, 11, 14])
        self.assertEqual(sorted({b for a, b in sweep}), [3, 5, 8, 10])
        self.assertTrue(all(a == 4 or b == 3 for a, b in sweep))

    def test_rejection_invalidates_larger_sizes_even_in_a_reverse_window(self):
        cfg = dict(probe_policy=POLICY, initial_shards=[14], initial_micro=[7],
                   micro_limits={"one": 14}, names=["one"], physical_memory_target=.60,
                   probe=dict(windows=2, sample_offsets=[0, 64]))
        for failed_offset in (0, 64):
            group = Mock(members=[{"samples": 128}])
            group.local.model.state_dict.return_value = {}
            visits = []
            def fake(*_):
                _, (size,), _ = group.configure.call_args.args
                offset = group.configure.call_args.kwargs["offset"]
                visits.append((size, offset))
                if size == 11 and offset == failed_offset:
                    raise ProbeCeilingExceeded("ceiling")
                rank = dict(count=14, loader_wait_s=.01, mps_forward_s=1 / size, mps_backward_s=.1,
                            physical_calls=[min(size, 14-i) for i in range(0, 14, size)],
                            gradient_delivery_s=.5, system_peak_bytes=10,
                            memory=dict(physical_free_fraction=.6, driver_bytes=2, allocator_budget_bytes=10))
                return dict(step_s=1., ranks=[rank], sync_wait_s=0.)
            log = Mock()
            with patch("lulouchi.core.job.update", side_effect=fake):
                winner = probe(group, cfg, log, lambda: None)
            self.assertEqual(winner["microbatches"], [7])
            self.assertEqual((14, 0) in visits, failed_offset == 64)
            self.assertTrue(any(call.args[0] == "probe-rejection" and
                                call.args[1]["microbatches"] == [14] for call in log.append.call_args_list))

    def test_missing_call_receipt_cannot_promote_a_plan(self):
        group = Mock(members=[{"samples": 64}])
        group.local.model.state_dict.return_value = {}
        cfg = dict(probe_policy=POLICY, initial_shards=[8], initial_micro=[4],
                   micro_limits={"one": 8}, names=["one"], probe={})
        with patch("lulouchi.core.job.update", return_value={"ranks": [{"count": 8}]}), \
                self.assertRaisesRegex(RuntimeError, "physical layout"):
            probe(group, cfg, Mock(), lambda: None)

    def test_different_local_caps_and_incompatible_backgrounds(self):
        base=trial([24,8],[profile(6.12),profile(4.26)])
        wide=trial([48,10],[profile(5.41),profile(4.47)])
        busy=trial([32,16],[profile(7,(2.5,3)),profile(4.6,window_service_images_s=[4.3,4.9])])
        caps,why=choose_micros([base,wide,busy],.01)
        self.assertEqual(caps,[24,10])
        self.assertEqual(why[0]["background_confounded"],[32])

    def test_rank_peak_does_not_discount_inactive_memory(self):
        rank = dict(count=2, loader_wait_s=.1, mps_forward_s=.2, mps_backward_s=.3,
                    system_peak_bytes=20, memory=dict(physical_bytes=100, physical_free_bytes=60),
                    samples=[dict(physical_bytes=100, physical_free_bytes=35)])
        self.assertEqual(rank_profiles([[dict(ranks=[rank])]])[0]["peak_bytes"], 65)

    def test_only_comparable_counter_units_break_service_tie(self):
        a=trial([8],[profile(8,dram_bytes_per_image=200)])
        b=trial([12],[profile(8.04,dram_bytes_per_image=175,peak_bytes=80)])
        self.assertEqual(choose_micros([a,b],.01)[0],[12])
        b["rank_profiles"][0].update(dram_bytes_per_image=None,dram_high_residency=.4)
        self.assertEqual(choose_micros([a,b],.01)[0],[8])

    def test_ceiling_applies_before_speed_including_min_gain(self):
        def row(rate,peak,wait):
            return dict(shards=[64,64],images_s=rate,root_wait_s=wait[0],rank_wait_s=wait,
                        observed_rate_range=[rate,rate],max_physical_used_fraction=peak)
        slow=row(7,[.60,.60],[0,0])
        fast=row(10,[.21,.30],[0,.9])
        even=row(9.97,[.4,.4],[.1,0])
        unsafe=row(20,[.61,.4],[0,0])
        missing=row(30,None,[0,0])
        for margin in (0,.01):
            self.assertEqual(choose_layout([slow,fast,even,unsafe,missing],.60,margin)["images_s"],9.97)
        with self.assertRaises(ValueError):
            choose_layout([unsafe,missing],.60,0)

    def test_low_coverage_and_out_of_window_counters(self):
        samples=[dict(interval_start=8,interval_end=10,background_cpu_cores=12,dram_bytes=1000),
                 dict(interval_start=10,interval_end=11,background_cpu_cores=.5,dram_bytes=30)]
        rank=dict(count=2,loader_wait_s=.1,mps_forward_s=.2,mps_backward_s=.3,
                  probe_started=10,probe_finished=12,system_peak_bytes=30,samples=samples)
        def result():return rank_profiles([[dict(ranks=[rank])]])[0]
        self.assertIsNone(result()["dram_bytes_per_image"])
        self.assertIsNone(result()["background_cpu_iqr"])
        samples.append(dict(interval_start=11,interval_end=12,background_cpu_cores=.5,dram_bytes=50))
        self.assertEqual(result()["dram_bytes_per_image"],40)
        self.assertEqual(result()["background_cpu_iqr"],[.5,.5])
        self.assertEqual(bandwidth_delta(("bytes",[(5,4)]),("bytes",[(3,5)])),{})
        self.assertEqual(bandwidth_delta(("residency",[(0,0),(0,0)]),
                                         ("residency",[(1,2),(3,4)])),{"dram_high_residency":.625})

    def test_normal_pressure_ceiling_rejects_probe_before_fit_guard(self):
        node=SimpleNamespace(physical_memory_target=.6,dynamic_balance=True,probe_only=True,
                             identity={"host":"worker"},base={"vm_pages":{"Swapouts":0}})
        with self.assertRaises(ProbeCeilingExceeded):
            Replica.check_physical(node,[dict(physical_free_fraction=.38,pressure=1,
                                              vm_pages={"Swapouts":0})],"before microbatch")

    def test_prepared_path_reverses_windows_and_remeasures_mixed_winner(self):
        group=Mock(members=[{"samples":1024},{"samples":1024}])
        group.local.model.state_dict.return_value={}
        cfg=dict(probe_policy=POLICY,require_shard_probe=True,initial_shards=[16,16],
                 initial_micro=[6,6],micro_limits={"m":10,"w":10},names=["m","w"],
                 probe=dict(windows=2,sample_offsets=[0,256]),physical_memory_target=.6)
        def fake(*_):
            shards,micros,_=group.configure.call_args.args
            ranks=[]
            for count,micro,ideal in zip(shards,micros,(4,9)):
                fwd=count*(1+abs(ideal-micro)/10)/10
                ranks.append(dict(count=count,physical_calls=[min(micro,count-j) for j in range(0,count,micro)],
                                  loader_wait_s=.01,mps_forward_s=fwd,mps_backward_s=.2,
                                  gradient_delivery_s=fwd+.2,system_peak_bytes=10,
                                  memory=dict(physical_free_fraction=.7, driver_bytes=2, allocator_budget_bytes=10)))
            return dict(step_s=max(r["gradient_delivery_s"] for r in ranks)+.05,ranks=ranks,sync_wait_s=.03)
        log=Mock()
        with patch("lulouchi.core.job.update",side_effect=fake):
            plan=probe(group,cfg,log,lambda:None)
        records=[c.args for c in log.append.call_args_list]
        self.assertEqual(next(x for k,x in records if k=="micro-selection")["microbatches"],[4,9])
        self.assertGreaterEqual(len({tuple(x["shards"]) for k,x in records if k=="trials"}),2)
        self.assertIn(plan["shards"],[x["shards"] for k,x in records if k=="trials"])
        self.assertEqual(plan["microbatches"],[4,9])
        sequence=[(c.args[1],c.kwargs["offset"]) for c in group.configure.call_args_list]
        fixed = [[4,4],[6,4],[4,6],[9,4],[4,9],[10,4],[4,10]]
        self.assertEqual(sequence[:2*len(fixed)],[(m,0) for m in fixed]+[(m,256) for m in reversed(fixed)])
        micro_rows = [x for stream,x in records if stream == "micro-trials"]
        self.assertTrue(all(row["shards"] == [16,16] for row in micro_rows))

    def test_rejected_combined_winner_falls_back_to_measured_reference(self):
        def measured(micros, rates, number):
            row = trial(micros, [profile(rate) for rate in rates])
            row.update(trial=number, phase="micro", images_s=9., rank_wait_s=[0., .1],
                       root_wait_s=0., observed_rate_range=[9., 9.],
                       max_physical_used_fraction=[.5, .4])
            return row, []
        calibrated = [measured([4, 4], [2, 2], 1),
                      measured([6, 4], [3, 2], 2),
                      measured([4, 8], [2, 3], 3)]
        settings = dict(initial_shards=[64, 64], physical_memory_target=.60, probe={})
        def measure(candidate, number, phase):
            if candidate["microbatches"] == [6, 8]:
                self.assertEqual(candidate["shards"], [64, 64])
                raise ProbeCeilingExceeded("Combined reference over the ceiling")
            self.assertEqual(candidate["microbatches"], [4, 4])
            rate = 9. if candidate["shards"] == [64, 64] else 12.
            return dict(calibrated[0][0], **candidate, trial=number, phase=phase, images_s=rate), []
        log = Mock()
        with patch("lulouchi.core.job.refine", return_value={"shards": [72, 56]}):
            plan = staged_probe(settings, [], calibrated, 3, measure, log)
        self.assertEqual(plan["shards"], [72, 56])
        self.assertEqual(plan["microbatches"], [4, 4])
        records = [call.args for call in log.append.call_args_list]
        self.assertTrue(next(row["fallback_to_reference"] for k, row in records if k == "micro-selection"))
        self.assertTrue(any(k == "trials" and row["shards"] == [64, 64] and row["trial"] > 3
                            for k, row in records))
        self.assertEqual(len([row for k, row in records if k == "probe-rejection"]), 1)
        with self.assertRaisesRegex(ValueError, "Missing common microbatch reference"):
            staged_probe(settings, [], calibrated[1:], 3, measure, Mock())

    def test_new_fit_requires_new_evidence_and_resume_keeps_its_plan(self):
        config = {"probe_policy": POLICY}
        self.assertFalse(current_probe(None, config, {}))
        self.assertTrue(current_probe(None, config, {}, resume=True))
        self.assertTrue(current_probe(None, config, {"probe_policy": POLICY}))

    def test_retune_uses_complete_return_even_if_worker_was_ready_first(self):
        def rank(ready, delivered):
            return dict(count=64, mps_forward_s=1., mps_backward_s=1., loader_wait_s=.5,
                        gradient_ready_s=ready, gradient_delivery_s=delivered)
        rows = [dict(ranks=[rank(3., 3.), rank(1., 9.)])]
        first, second = retune(rows, [64, 64])
        self.assertEqual(first + second, 128)
        self.assertGreater(first, second)
        rows[0]["ranks"][1] = rank(1., 1.5)
        first, second = retune(rows, [64, 64])
        self.assertGreater(second, first)
