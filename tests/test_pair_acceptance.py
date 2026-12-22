"""Regression coverage for pair-only recovery, audit evidence and fit progress."""

import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lulouchi.prepare import cases as prepare_case
from lulouchi.core.job import update
from lulouchi.fixed_training import input_digest, sample_digests, update_audit
from lulouchi.prepare.session import probe_output
from lulouchi.train_preflight import check


@contextlib.contextmanager
def in_directory(path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


class PairAcceptanceTests(unittest.TestCase):
    def test_pair_recovery_uses_only_pair_receipts_and_preserves_existing_model(self):
        peers = [dict(name="worker", host="192.0.2.2", python="/venv/bin/python")]
        with TemporaryDirectory() as path, in_directory(path), \
                patch("lulouchi.prepare.project.Project") as project, \
                patch("lulouchi.prepare.session.configuration", return_value=dict(peers=peers)):
            prepare_case.recovery()
            project.assert_called_once_with("job-pair.json")
            job = json.loads(Path("job-recovery-pair.json").read_text())
            self.assertEqual((job["epochs"] * job["samples_per_epoch"], job["global_batch"]), (960, 12))
            self.assertEqual(json.loads(Path(job["pool"]).read_text())["cluster"]["workers"], peers)
            self.assertFalse(Path("job-recovery-three.json").exists())
            Path("recovery_model.py").write_text("# custom")
            with self.assertRaises(FileExistsError):
                prepare_case.recovery("pair")
            self.assertEqual(Path("recovery_model.py").read_text(), "# custom")

    def test_original_recovery_generates_both_pools(self):
        peers = [dict(name=f"rank-{i}", host=f"192.0.2.{i}", python="/venv/bin/python") for i in (1, 2)]
        with TemporaryDirectory() as path, in_directory(path), \
                patch("lulouchi.prepare.project.Project") as project, \
                patch("lulouchi.prepare.session.configuration", return_value=dict(peers=peers)):
            Path("job-elastic-source.json").touch()
            prepare_case.recovery()
            project.assert_called_once_with("job-elastic-source.json")
            for count, name in enumerate(("pair", "three"), 1):
                pool = json.loads(Path(f"pool-recovery-{name}.json").read_text())
                self.assertEqual(pool["cluster"]["workers"], peers[:count])

    def test_row_audit_survives_different_microbatches(self):
        x = torch.arange(24).view(8, 3)
        y = torch.arange(8)
        rows = sample_digests((x, {"target": y}), 8)
        self.assertEqual(rows, sample_digests((x[:5], {"target": y[:5]}), 5)
                         + sample_digests((x[5:], {"target": y[5:]}), 3))
        self.assertNotEqual(rows, sample_digests((x, {"target": y.flip(0)}), 8))
        self.assertIsNone(sample_digests((x, 42), 8))
        self.assertIsNone(sample_digests((x, y[1:]), 8))

    def test_norm_collision_and_missing_gradient(self):
        layer = torch.nn.Linear(2, 1, bias=False)
        layer.weight.grad = torch.tensor([[3., 4.]])
        first = update_audit(layer, {})
        layer.weight.grad.neg_()
        second = update_audit(layer, {})
        self.assertEqual(first["gradient_l2"], second["gradient_l2"])
        self.assertNotEqual(first["gradients_sha256"], second["gradients_sha256"])
        layer.weight.grad.zero_()
        zero = update_audit(layer, {})
        layer.weight.grad = None
        self.assertNotEqual(zero["gradients_sha256"], update_audit(layer, {})["gradients_sha256"])

    def test_post_optimizer_audit_is_opt_in(self):
        layer = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(layer.parameters(), lr=.1, momentum=.9)
        group = SimpleNamespace(local=SimpleNamespace(model=layer, coordinator_memory=lambda *args: None),
                                shards=[2], micro=[2])
        def backward():
            layer(torch.ones(2, 2)).sum().backward()
            return dict(ranks=[{}], numerics=update_audit(layer, {}))
        group.backward = backward
        before = input_digest(layer.state_dict())
        with patch("torch.mps.synchronize"):
            record = update(group, opt, lambda: None)["numerics"]
            self.assertNotEqual(before, record["model_sha256"])
            self.assertEqual(record["model_sha256"], input_digest(layer.state_dict()))
            self.assertEqual(record["optimizer_sha256"], input_digest(opt.state_dict()))
            group.backward = lambda: dict(ranks=[{}])
            with patch("lulouchi.fixed_training.input_digest", side_effect=AssertionError):
                self.assertNotIn("numerics", update(group, opt, lambda: None))

    def test_console_shows_fit_counts_without_private_traceback(self):
        log, console = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(console), probe_output(log) as fd:
            os.write(fd, b"[fit] step=5 processed=40/128\nprivate traceback\n[fit] checkpoint durable=32/128\n")
        self.assertIn("private traceback", log.getvalue())
        self.assertNotIn("private", console.getvalue())
        self.assertIn("processed=40/128", console.getvalue())
        self.assertIn("durable=32/128", console.getvalue())

    def test_cpu_spike_remains_silent(self):
        def report(values):
            return json.dumps(dict(ready=True, reasons=[], idle_window=dict(system_cpu_pct=values),
                                   samples=[dict(swapins=0, swapouts=0)] * 3))
        with patch("lulouchi.train_preflight.read_config", return_value=dict(cluster=dict(workers=[]))), \
                patch("subprocess.check_output", side_effect=[report([30, 62]), report([28, 32])]), \
                patch("time.sleep"), contextlib.redirect_stderr(io.StringIO()) as messages:
            self.assertTrue(check("pool.json", purge="off")["ready"])
            self.assertEqual(messages.getvalue(), "")


    def test_epoch_rejects_shifted_or_incomplete_tail_and_wrong_denominator(self):
        from lulouchi.reports.compare_epochs import verify_epoch
        rows = []
        for i, start in enumerate(range(0, 500000, 1280)):
            stop = min(start + 1280, 500000)
            n = stop - start
            rank = dict(count=n, sample_start=start, sample_stop=stop,
                        physical_calls=[min(256, n - j) for j in range(0, n, 256)])
            rows.append(dict(step=i + 1, sample_start=start, sample_stop=stop, micro=[256],
                             loss_units=n, ranks=[rank], shards=[n]))
        verify_epoch(rows, 500000, 1280)
        for changed in (dict(loss_units=1280), dict(sample_start=499201),
                        dict(shards=[1280]), dict(micro=[255])):
            with self.assertRaises(ValueError):
                verify_epoch(rows[:-1] + [dict(rows[-1], **changed)], 500000, 1280)
        with self.assertRaises(ValueError):
            verify_epoch(rows[:-1], 500000, 1280)

    def test_audit_reader_does_not_accept_equal_norm_as_equal_gradient(self):
        from lulouchi.reports import inspect_run
        rank = dict(count=1, input_sha256=["batch"], sample_sha256=["example"], physical_calls=[1])
        base = dict(bn_buffers_sha256="bn", bn_layers=1, gradient_l2=4.,
                    model_sha256="model", optimizer_sha256="optimizer")
        row = dict(loss_units=1, loss=1., ranks=[rank], numerics=base)
        with self.assertRaises(ValueError):
            inspect_run.audit_rows([row])
        streams = [[(1., dict(row, numerics=dict(base, gradients_sha256=g)))] for g in ("A", "B")]
        with patch.object(inspect_run, "compare_fit", return_value=dict(updates=1, samples=1)), \
                patch.object(inspect_run, "fixed_rows", side_effect=streams):
            result = inspect_run.compare_audits(["control", "retry"])
        self.assertFalse(result["matched"])
        self.assertEqual(result["comparisons"][0]["first_difference"], {"gradients_sha256": 1})
