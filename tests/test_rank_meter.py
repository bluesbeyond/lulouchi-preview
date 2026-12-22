"""CPU fixtures for per-step memory, bandwidth and rank attribution."""

from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi import fixed_training as fixed
from lulouchi.monitoring import probe_load as load


class BandwidthTests(unittest.TestCase):
    def test_monotonic_byte_and_residency_intervals_are_distinct(self):
        rdwr = ("bytes", [(100, 400)])
        self.assertEqual(load.bandwidth_interval((2., rdwr), (2.25, ("bytes", [(130, 420)]))),
                         {"duration_s": .25, "dram_bytes": 50})
        self.assertEqual(load.bandwidth_interval((2., rdwr), (3., rdwr)),
                         {"duration_s": 1., "dram_bytes": 0})
        start = (4., ("residency", [(3, 6), (2, 8)]))
        end = (6., ("residency", [(4, 8), (5, 12)]))
        self.assertEqual(load.bandwidth_interval(start, end),
                         {"duration_s": 2., "dram_high_residency": .625})

    def test_missing_reset_mixed_or_partial_readings_are_unavailable(self):
        rdwr = ("bytes", [(100, 400)])
        self.assertEqual(load.bandwidth_interval(None, (2., rdwr)), {})
        for finish in (2., 0., float("nan"), float("inf"), "3", True):
            with self.subTest(finish=finish):
                self.assertEqual(load.bandwidth_interval((2., rdwr), (finish, rdwr)), {})
        for sample in (None, (), ("bytes", []), ("bytes", [(1,)]), ("bytes", [(1, 2), (3, 4)]),
                       ("bytes", [(True, 1)]), ("bytes", [(0, .5)]), ("bytes", [(-1, 1)]),
                       ("bytes", [(99, 510)]), ("bytes", [(350, 390)]), ("other", [(110, 440)]),
                       ("residency", [(1, 5), (3, 9)])):
            with self.subTest(sample=sample):
                self.assertEqual(load.bandwidth_interval((1., rdwr), (2., sample)), {})
        initial = ("residency", [(1, 4), (2, 3)])
        for parts in ([(2, 5)], [(6, 5), (3, 4)], [(1, 4), (3, 5)], [(4, 5), (3, 7)]):
            with self.subTest(parts=parts):
                self.assertEqual(load.bandwidth_delta(initial, ("residency", parts)), {})

    def test_partial_hardware_channels_do_not_count(self):
        # Exercise the decoder with plain Python stand-ins for IOReport calls.
        source = load.Bandwidth.__new__(load.Bandwidth)
        source.key = "channels"
        source.bands = {}
        source.sample = lambda *args: channels
        source.get = lambda sample, key: sample
        source.count = len
        source.at = lambda array, index: array[index]
        source.name = lambda ch: ch[0]
        source.text = str
        source.unit = lambda ch: ch[1]
        source.value = lambda ch, index: ch[2]
        source.bins = lambda ch: len(ch[1])
        source.label = lambda ch, index: ch[1][index][0]
        source.residence = lambda ch, index: ch[1][index][1]
        source.release = Mock()
        channels = [("DCS RD", "B", 4), ("DCS WR", "B", 2)]
        self.assertEqual(source.values((), None), (4, 2))
        channels.pop()
        self.assertIsNone(source.values((), None))
        channels.append(("DCS WR", "KiB", 12))
        self.assertIsNone(source.values((), None))
        bands = [("128 GB/s", 6), ("256 GB/s", 3), ("512 GB/s", 2)]
        channels = [("AMCC0 RD+WR", bands)]
        self.assertEqual(source.values((), 0), (5, 11))
        bands.pop()
        self.assertIsNone(source.values((), 0))
        bands[:] = [("128 GB/s", 9), ("256 GB/s", 8), ("512 GB/s", 1)]
        self.assertIsNone(source.values((), 0))  # Last bin reset despite a higher total.
        self.assertEqual(source.release.call_count, 6)

    def test_background_cpu_does_not_duplicate_dram(self):
        with patch.object(load, "process_snapshot", side_effect=[{10: (2, 1.)}, {10: (2, 1.5)}]), \
             patch.object(load.time, "time", side_effect=[12., 13.]), patch.object(load, "Bandwidth") as source:
            cpu = load.ProbeLoad()
            self.assertEqual(cpu.read(), {})
            self.assertEqual(cpu.read(), dict(interval_start=12., interval_end=13., background_cpu_cores=.5))
            source.assert_not_called()


def snapshot(**changes):
    return dict(physical_free_fraction=.7, vm_pages={"Swapouts": 0, "Swapins": 0},
                pressure=1, driver_bytes=5, tensor_bytes=4, system_used_bytes=100,
                allocator_budget_bytes=200) | changes


class RankMeterTests(unittest.TestCase):
    def test_only_probe_and_dynamic_fit_open_rank_counters(self):
        with patch.object(fixed.threading, "Thread"), patch.object(fixed, "Bandwidth") as source:
            plain = fixed.Meter()
            self.assertIsNone(plain.bandwidth)
            plain.close()
            source.assert_not_called()
            for probe in (True, False):
                meter = fixed.Meter(probe=probe, dynamic_balance=True)
                self.assertEqual(meter.probe_load is not None, probe)
                meter.close()
            self.assertEqual(source.call_count, 2)
            self.assertEqual(source.return_value.close.call_count, 2)

    def test_one_interval_wraps_both_physical_calls_even_when_counters_are_missing(self):
        for probe in (True, False):
            with self.subTest(probe=probe):
                self.check_calls(probe)

    def check_calls(self, probe):
        events = []
        readings = iter([("bytes", [(5, 8)]), ("bytes", [(8, 12)]) if probe else None])
        source = load.Bandwidth.__new__(load.Bandwidth)
        source.snapshot = lambda: events.append("counter") or next(readings)
        replica = fixed.Replica.__new__(fixed.Replica)
        replica.prepared, replica.audit_positions, replica.receives_batches = True, False, True
        replica.probe_only, replica.probing, replica.dynamic_balance = probe, True, not probe
        replica.base = snapshot()
        replica.physical_memory_target = .65
        replica.model = Mock()
        replica.sampler = SimpleNamespace(count=3, micro=2)
        replica.precision = "fp32"
        replica.cleanup = Mock()
        replica.cleanup.before_microbatch.return_value = None
        replica.meter = SimpleNamespace(bandwidth=source, drain=lambda: [snapshot(driver_bytes=8)])
        # Only CPU tensors participate. MPS calls below are all stand-ins.
        def loss_parts(model, item, count, device, *, expected):
            events.append("forward")
            self.assertEqual(len(item), count)
            return item.sum(), count
        replica.spec = SimpleNamespace(checked=False, loss_parts=loss_parts)
        batches = [(torch.ones(n, requires_grad=True), (torch.zeros(n),) * 3) for n in (2, 1)]
        with patch("lulouchi.resource_probe.thermal_pressure", return_value="nominal") as thermal, \
             patch.object(fixed, "counters") as vm, patch.object(fixed, "sample", side_effect=snapshot), \
             patch.object(torch, "mps") as mps, patch.object(load, "time") as clock:
            clock.monotonic.side_effect = [1., 1.5]
            vm.return_value.read.side_effect = snapshot
            mps.synchronize.side_effect = lambda: events.append("sync")
            mps.driver_allocated_memory.side_effect = [80, 90, 55, 35]
            mps.current_allocated_memory.side_effect = [75, 30, 40, 10]
            row = replica.compute(3, batches)
            thermal.assert_called_once_with()
        self.assertEqual(events, ["counter", "forward", "sync", "sync", "forward", "sync", "sync", "counter"])
        self.assertEqual(row["physical_calls"], [2, 1])
        self.assertEqual(row["bandwidth"], {"duration_s": .5, "dram_bytes": 7} if probe else {})
        self.assertEqual((row["peak_driver_bytes"], row["peak_tensor_bytes"]), (90, 75))
        self.assertEqual(row["memory"]["allocator_budget_bytes"], 200)
        self.assertEqual(row["thermal"], "nominal")
        with patch.object(fixed, "sample", return_value=snapshot(driver_bytes=120, tensor_bytes=45)):
            replica.coordinator_memory("after_optimizer_before_publication", row)
        self.assertEqual((row["peak_driver_bytes"], row["peak_tensor_bytes"]), (120, 75))

    def test_coordinator_consumes_meter_samples_before_publication(self):
        replica = fixed.Replica.__new__(fixed.Replica)
        replica.base = snapshot()
        replica.identity = {"host": "fixture"}
        replica.probe_only, replica.dynamic_balance = False, True
        replica.physical_memory_target = .6
        with patch.object(fixed.threading, "Thread"):
            replica.meter = fixed.Meter()
        row = dict(samples=[], system_peak_bytes=0, peak_driver_bytes=0)
        with patch.object(fixed, "sample", side_effect=[snapshot(at=3.), snapshot(at=5.)]):
            replica.meter.rows.append(snapshot(at=2., driver_bytes=90))
            replica.coordinator_memory("after_gradient_merge", row)
            replica.meter.rows.append(snapshot(at=4., system_used_bytes=180))
            replica.coordinator_memory("after_optimizer_before_publication", row)
        self.assertEqual([r["at"] for r in row["samples"]], [2., 3., 4., 5.])
        self.assertEqual((row["system_peak_bytes"], row["peak_driver_bytes"]), (180, 90))
        self.assertEqual(replica.meter.drain(), [])
        replica.meter.rows.append(snapshot(at=6., pressure=4))
        with patch.object(fixed, "sample", return_value=snapshot(at=7.)):
            with self.assertRaises(fixed.ResourceGuardError):
                replica.coordinator_memory("after_gradient_merge", row)

    def test_meter_captures_memory_after_slow_device_queries_under_drain_lock(self):
        with patch.object(fixed.threading, "Thread"):
            meter = fixed.Meter()
        events = []
        meter.stop = Mock()
        meter.stop.wait.side_effect = [False, True]

        def read():
            events.append(("vm", meter.lock.locked()))
            return dict.fromkeys(("at", "system_used_bytes", "physical_free_fraction", "physical_bytes",
                                  "physical_free_bytes", "inactive_bytes", "speculative_bytes", "compressed_bytes",
                                  "wired_bytes", "file_backed_bytes", "process_bytes", "pressure", "vm_pages", "boot_id"), 1)

        with patch.object(fixed, "cpu_ticks", return_value=None), patch.object(fixed, "counters") as vm, \
                patch.object(fixed, "optional", side_effect=lambda _: events.append(("io", meter.lock.locked()))), \
                patch.object(torch, "mps"):
            vm.return_value.read.side_effect = read
            meter.run()
        self.assertEqual(events, [("io", False), ("io", False), ("vm", True)])
        self.assertEqual(len(meter.drain()), 1)

    def test_invalid_mps_counters_cannot_lower_a_peak(self):
        for value in (-1, True, float("nan"), None):
            with self.assertRaises(fixed.ResourceGuardError):
                fixed._record_mps_peaks({}, value, 40)


class RankCeilingTests(unittest.TestCase):
    def test_coordinator_peak_has_rank_zero(self):
        replica = fixed.Replica.__new__(fixed.Replica)
        replica.base = snapshot()
        replica.identity = {"host": "fixture"}
        replica.probe_only, replica.dynamic_balance = True, False
        replica.physical_memory_target = .6
        replica.meter = Mock(drain=list)
        with patch.object(fixed, "sample", return_value=snapshot(physical_free_fraction=.38)), \
             self.assertRaises(fixed.ProbeCeilingExceeded) as caught:
            replica.coordinator_memory("after_gradient_merge", {"samples": [], "system_peak_bytes": 0})
        self.assertEqual(caught.exception.ranks, (0,))

    def raise_failures(self, local, remote):
        group = fixed.ActiveGroup.__new__(fixed.ActiveGroup)
        group.local, group.pool = Mock(probe_only=True), Mock()
        group.local.compute.side_effect = local
        group.local.compute.return_value = {}
        group.shards = [1] * (1 + len(remote))
        group.model_packet = lambda: {"buffers": {}}
        group.links, group.remote_iterators = [Mock() for _ in remote], []
        futures = []
        for error in remote:
            future = Future()
            if error is None:
                future.set_result({})
            else:
                future.set_exception(error)
            futures.append(future)
        group.pool.submit.side_effect = futures
        group._backward()

    def test_collects_all_affected_ranks_from_link_order(self):
        self.assertEqual(fixed.ProbeCeilingExceeded("unknown").ranks, ())
        for local, expected in ((None, (2, 3)), (fixed.ProbeCeilingExceeded("here"), (0, 2, 3))):
            with self.assertRaises(fixed.ProbeCeilingExceeded) as caught:
                self.raise_failures(local, [None, fixed.ProbeCeilingExceeded("a"), fixed.ProbeCeilingExceeded("b")])
            self.assertEqual(caught.exception.ranks, expected)

    def test_hard_failure_wins_over_every_reversible_ceiling(self):
        for local in (None, fixed.ProbeCeilingExceeded("here")):
            with self.assertRaisesRegex(fixed.ResourceGuardError, "hard failure"):
                self.raise_failures(local, [fixed.ProbeCeilingExceeded("peer"),
                                            fixed.ResourceGuardError("hard failure")])
