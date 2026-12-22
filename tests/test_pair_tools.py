"""Offline tests for environment setup and the two-host receipt reader."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lulouchi import __build__, __version__
from lulouchi.pair_report import summarize
from lulouchi.pair_setup import setup


class PairToolsTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        wheel = root / f"lulouchi-{__version__}-{__build__}-py3-none-any.whl"
        wheel.write_bytes(b"synthetic package")
        self.args = SimpleNamespace(pool=root / "pool.json", root=root, worker_root=None,
                                    wheel=wheel, sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                                    worker_python="/opt/base/python", host="worker.invalid", bind_address=None,
                                    requirements=None, wheelhouse=None, worker_wheelhouse=None)

    def test_setup_uses_same_artifacts_and_checks_before_publication(self):
        with patch("lulouchi.pair_setup.install", side_effect=["/a/python", "/b/python"]) as install, \
                patch("lulouchi.pair_setup.subprocess.run") as run:
            receipt = setup(self.args)
            self.assertEqual(receipt["wheel_sha256"], self.args.sha256)
            first, second = install.call_args_list
            self.assertEqual(first.args[-1], second.args[-1])
            self.assertEqual(json.loads(self.args.pool.read_text())["cluster"]["workers"],
                             [dict(host="worker.invalid", python="/b/python")])
            command = run.call_args.args[0]
            self.assertEqual(command[0], "/a/python")
            self.assertIn("/b/python", command)
            self.assertNotIn("--steps", command)
            with self.assertRaises(FileExistsError):
                setup(self.args)
            self.assertEqual(install.call_count, 2)

    def test_another_build_cannot_be_installed_as_current(self):
        self.args.wheel = self.args.wheel.with_name(f"lulouchi-{__version__}-py3-none-any.whl")
        with self.assertRaisesRegex(ValueError, "wheel"):
            setup(self.args)

    def test_bad_digest_or_failed_roundtrip_never_publishes(self):
        with patch("lulouchi.pair_setup.install", return_value="/opt/venv/python") as install:
            digest = self.args.sha256
            self.args.sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA256"):
                setup(self.args)
            install.assert_not_called()
            self.args.sha256 = digest
            with patch("lulouchi.pair_setup.subprocess.run", side_effect=subprocess.CalledProcessError(1, [])):
                with self.assertRaises(subprocess.CalledProcessError):
                    setup(self.args)
            self.assertFalse(self.args.pool.exists())

    @staticmethod
    def cpu():
        return [dict(event="cpu_verified", rows=8, shards=[5, 3]),
                dict(event="python_audit", role="worker", socket_attempts=0, blocked=0, ssh=0),
                dict(event="python_audit", role="controller", socket_attempts=0, blocked=0, ssh=1)]

    def test_missing_worker_and_unexpected_network(self):
        rows = self.cpu()
        self.assertEqual(summarize(rows, 0)["ssh_sessions"], 1)
        with self.assertRaises(ValueError):
            summarize(rows + [dict(event="baseline")], 0)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 0)
        rows[1]["socket_attempts"] = 1
        with self.assertRaises(ValueError):
            summarize(rows, 0)

    def test_complete_device_sequence_and_both_hosts_required(self):
        sample = dict(physical_bytes=100, physical_free_bytes=45, inactive_bytes=30, speculative_bytes=2,
                      compressed_bytes=3, pressure=1, thermal="nominal", swapins=0, swapouts=0,
                      tensor_bytes=3, process_bytes=7, driver_bytes=6)
        rows = self.cpu()
        rows[-1]["ssh"] = 2
        rows.append(rows[1].copy())
        def device(event, **fields):
            return dict(event=event, ranks=[sample.copy(), sample.copy()], **fields)
        rows.extend([device("baseline"), device("forward", phase="measured", index=1),
                     device("measured", index=1, optimizer_step=1, input_bytes=12, sizes=[5, 3],
                            timings=dict(remote_backward_s=[.01]), seconds=.1),
                     device("before_release"), device("after_release"),
                     dict(event="complete", measured_updates=1, stress_updates=0)])
        self.assertEqual(summarize(rows, 1)["ranks"][1]["min_free_fraction"], .45)
        for key, value in (("swapins", 1), ("physical_free_bytes", 20), ("pressure", 2),
                           ("physical_bytes", 200), ("memory_action", "hold")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows[5]["ranks"][1] = dict(sample, **{key: value})
                summarize(rows, 1)
        rows[5]["ranks"][1] = sample.copy()
        rows[5]["index"] = 2
        with self.assertRaises(ValueError):
            summarize(rows, 1)
