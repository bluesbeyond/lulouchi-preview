"""Guard the facts used in a completed epoch receipt."""
import unittest

from examples.three_mac_inaturalist.epoch_receipt import rank_summary


def reading(free=600, **extra):
    return dict(physical_bytes=1000, physical_free_bytes=free, physical_free_fraction=free/1000,
                boot_id="not-for-export", inactive_bytes=100, speculative_bytes=25,
                compressed_bytes=15, wired_bytes=20, file_backed_bytes=55, pressure=1,
                process_bytes=48, driver_bytes=40, tensor_bytes=30,
                vm_pages=dict(Swapins=6, Swapouts=3), **extra)


def block(*samples):
    return dict(memory=reading(), samples=list(samples), count=5, physical_calls=[3, 2],
                mps_forward_s=2, mps_backward_s=3, loader_wait_s=.5)


class ReceiptTests(unittest.TestCase):
    def test_rank_local_memory_and_missing_counters(self):
        result = rank_summary([block(reading(450, gpu_pct=78)), block()])
        self.assertEqual(result["minimum_free_bytes"], 450)
        self.assertEqual(result["maximum_occupied_fraction"], .55)
        self.assertEqual((result["images"], result["calls"]), (10, 4))
        self.assertEqual(result["total_mps_backward_s"], 6)
        self.assertEqual(result["peak_driver_bytes"], 40)
        self.assertEqual(result["peak_process_bytes"], 48)
        self.assertIsNone(result["bandwidth"])
        self.assertIsNone(result["total_response_bytes"])
        self.assertNotIn("not-for-export", str(result))

    def test_missing_or_unsafe_headroom(self):
        for change in [dict(boot_id="other"), dict(physical_free_fraction=.9),
                       dict(physical_free_bytes=200, physical_free_fraction=.2)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                rank_summary([block({**reading(), **change})])

    def test_wire_traffic_and_counter_are_separate(self):
        entry = dict(block(), response_bytes=100, bandwidth=dict(duration_s=2, dram_bytes=900))
        result = rank_summary([entry])
        self.assertEqual(result["total_response_bytes"], 100)
        self.assertEqual(result["bandwidth"]["dram_bytes_s"], 450)
        self.assertEqual(result["bandwidth"]["dram_bytes_per_image"], 180)
