import os
import unittest
from unittest.mock import patch

try:
    from lulouchi import train_memory
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(str(exc)) from exc


class MemoryBudgetTests(unittest.TestCase):
    def test_collect_is_explicit_and_ordered(self):
        events=[]
        with patch.object(train_memory, "counters") as counters, \
             patch.object(train_memory.torch,"mps") as mps, \
             patch.object(train_memory.gc,"collect") as collect:
            counters.return_value.read.side_effect = dict
            mps.synchronize.side_effect = lambda: events.append("sync")
            collect.side_effect = lambda: events.append("gc") or 7
            mps.empty_cache.side_effect = lambda: events.append("cache")
            self.assertNotIn("python_collected", train_memory.sample())
            self.assertEqual(events, [])
            with self.assertRaises(ValueError):
                train_memory.sample(collect_garbage=True)
            train_memory.sample(release_cache=True)
            self.assertEqual(events, ["sync","cache"])
            row=train_memory.sample(release_cache=True,collect_garbage=True)
            self.assertEqual(events[-3:], ["sync","gc","cache"])
            self.assertEqual(row["python_collected"], 7)

    def test_physical_target_budgets_each_devices_actual_free_pages(self):
        with (
            patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="1"),
            patch.object(train_memory, "counters") as counters,
            patch.object(train_memory.torch, "mps") as mps,
        ):
            counters.return_value.read.return_value = dict(
                physical_bytes=5120, physical_free_bytes=4600, system_used_bytes=380
            )
            mps.recommended_max_memory.return_value = 5000
            mps.driver_allocated_memory.return_value = 0
            bound = train_memory.sample(.60, use_physical_free=True)
            self.assertEqual(bound["allocator_budget_bytes"], 2552)
            mps.set_per_process_memory_fraction.assert_called_once_with(2552 / 5000)

    def test_allocator_can_only_tighten_a_positive_environment_limit(self):
        for external, expected in [("0.125", 0.125), ("0.9", 0.5), ("0", 0.5)]:
            with self.subTest(external=external), \
                 patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=external), \
                 patch.object(train_memory, "counters") as counters, \
                 patch.object(train_memory.torch, "mps") as mps:
                counters.return_value.read.return_value = dict(physical_bytes=100, physical_free_bytes=80, system_used_bytes=5)
                mps.recommended_max_memory.return_value = 100
                mps.driver_allocated_memory.return_value = 0
                result = train_memory.sample(.7)
                mps.set_per_process_memory_fraction.assert_called_once_with(expected)
                self.assertEqual(result["allocator_budget_bytes"], int(expected * 100))
                limited = train_memory.sample(.7, limit_bytes=10)
                self.assertEqual(limited["allocator_budget_bytes"], 10)

    def test_legacy_allocator_never_spends_inactive_pages(self):
        with patch.object(train_memory, "counters") as counters, patch.object(train_memory.torch, "mps") as mps:
            vm = dict(physical_bytes=100, physical_free_bytes=30, system_used_bytes=10)
            counters.return_value.read.return_value = vm
            mps.recommended_max_memory.return_value = 100
            mps.driver_allocated_memory.return_value = 0
            self.assertEqual(train_memory.sample(.95, use_physical_free=False)["allocator_budget_bytes"], 10)
            vm["physical_free_bytes"] = 20
            with self.assertRaisesRegex(RuntimeError, "free floor"):
                train_memory.sample(.70)

    def test_vm_stat_and_mach_agree_with_large_inactive_count(self):
        from lulouchi import resource_probe
        page = 16384
        vm = train_memory.VM(free=25, speculative=5, inactive=55, wired=10, compressor=4, file_backed=53)
        row = train_memory.page_breakdown(vm, page, 100*page)
        self.assertEqual(row["physical_free_fraction"], .20)
        self.assertEqual(row["physical_occupied_bytes"], 80*page)
        lines = ["Mach Virtual Memory Statistics: (page size of 16384 bytes)",
                 "Pages free: 20.", "Pages inactive: 55.", "Pages speculative: 5.",
                 "Pages occupied by compressor: 4.", "Pages wired down: 10.", "File-backed pages: 53."]
        with patch.object(resource_probe, "run", return_value="\n".join(lines).encode()):
            display = resource_probe.memory_readings()
        for key in ("physical_free", "inactive", "speculative", "wired", "compressed", "file_backed"):
            self.assertEqual(row[key + "_bytes"], display[key + "_bytes"])
        self.assertEqual(display["memory_available"], 75*page)
        with self.assertRaisesRegex(RuntimeError, "floor"):
            train_memory.physical_margins(dict(row, physical_bytes=100*page, host="a"), .70, .20)

    def test_boot_and_hardware_change_probe_fingerprint(self):
        from lulouchi import resource_probe
        state = {"kern.bootsessionuuid": "first", "hw.memsize": "1000"}
        counters = {"swapins": 1, "swapouts": 2}
        with patch.object(resource_probe, "memory_readings", return_value=counters), \
                patch.object(resource_probe, "device_id", return_value="fixture"), \
                patch.object(resource_probe, "sysctl", side_effect=lambda k: state.get(k, "mock")):
            original = resource_probe.probe_fingerprint("test", "test")
            for key in state:
                with patch.dict(state, {key: "different"}):
                    self.assertNotEqual(resource_probe.probe_fingerprint("test", "test"), original)
            for key in counters:
                with patch.dict(counters, {key: 3}):
                    self.assertNotEqual(resource_probe.probe_fingerprint("test", "test"), original)
                with patch.dict(counters, {key: None}), self.assertRaises(ValueError):
                    resource_probe.probe_fingerprint("test", "test")
            state["kern.bootsessionuuid"] = ""
            with self.assertRaises(ValueError):
                resource_probe.probe_fingerprint("test", "test")
