"""Rank-local forwards in a native loop. The device tests use real MPS on both processes."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from lulouchi import parallelize
from lulouchi.misc.contribution import report
from lulouchi.prepare.session import workload_config
from tests.fixture_encoder import Encoder
from tests.test_physical_memory import snapshot
from tests.test_batch_runtime import native_pool, update, global_loss


def device_loss(y):
    # Materialize only the operands of this caller's known-sensitive MPS kernel.
    view = y[:, :4]
    target = (1 + .25 * view.mean(0)).expand_as(view)
    return nn.functional.smooth_l1_loss(view.contiguous(), target.contiguous())


@contextmanager
def device_pool(model, **options):
    with tempfile.TemporaryDirectory() as tmp, patch("lulouchi.peer.ssh_args", return_value=["/bin/sh", "-c"]):
        config = Path(tmp) / "nodes.json"
        worker = dict(host="local-test-worker", python=sys.executable)
        config.write_text(json.dumps(dict(cluster=dict(workers=[worker], **options),
                                          training=dict(profile_steps=True, profile_layouts=True))))
        with parallelize(model, config) as pool:
            yield pool


class RankCalls(unittest.TestCase):
    def test_boundary_copy_preserves_global_objective_and_gradient(self):
        a = torch.randn(23, 5, requires_grad=True)
        raw, narrow = global_loss(a), device_loss(a)
        torch.testing.assert_close(raw, narrow)
        torch.testing.assert_close(torch.autograd.grad(raw, a), torch.autograd.grad(narrow, a))

    def test_preserve_ownership_and_report_every_forward(self):
        torch.manual_seed(374)
        model = Encoder()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, LULOUCHI_RUN_DIR=folder):
            with native_pool(deepcopy(model), shard_weights=[5, 3], rank_microbatches=[5, 2]) as pool:
                x = torch.randn(8, 3, 4, 5)
                torch.testing.assert_close(update(pool, x, global_loss), update(model, x, global_loss),
                                           rtol=2e-5, atol=2e-6)
                call, = pool.last_batch["calls"]
                self.assertEqual((call["sizes"], call["physical_calls"]), ((5, 3), [[5], [2, 1]]))
                chunks = call["layouts"]["workers"][0]["layout"]["chunks"]
                self.assertEqual([c["input"][0]["shape"][0] for c in chunks], [2, 1])
                self.assertEqual(call["layouts"]["sent"][0]["tensors"][0]["shape"][0], 3)
                with self.assertRaises(ValueError):
                    pool.set_rank_microbatches([4, 0])
                self.assertEqual(pool.rank_microbatches, (5, 2))
            result = report(folder)["native"]
            self.assertEqual([(r["rows"], r["physical_calls"]) for r in result["ranks"]], [(5, 1), (3, 2)])
            self.assertEqual(result["ranks"][1]["worker_backward"]["verified"], 1)

    def test_prepared_plan_preserves_cap_and_explicit_smaller_limit(self):
        config = dict(model={}, code_dir=".", peers=[dict(host="worker.invalid")])
        plan = dict(shards=[14, 10], microbatches=[7, 5])
        for options, expected in (({}, [7, 5]), (dict(rank_microbatches=[6, 8]), [6, 5])):
            project = SimpleNamespace(cfg=dict(cluster=options, training={}))
            cluster = workload_config(project, config, plan)["cluster"]
            self.assertEqual(cluster["rank_microbatches"], expected)
            self.assertEqual(cluster["shard_weights"], plan["shards"])

    def test_different_modes_and_coupled_model_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, "rank_microbatches"):
            with native_pool(nn.Linear(2, 1), rank_microbatches=[3, 2], microbatch_limits=[3, 2]):
                self.fail()
        with native_pool(nn.BatchNorm1d(3), rank_microbatches=[2, 1]) as pool:
            with self.assertRaisesRegex(ValueError, "batch statistics"):
                pool(torch.randn(8, 3))

    def test_optimizer_boundary_adjusts_only_the_pressured_rank(self):
        self.check_boundaries(native_pool)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_real_mps_updates_with_synthetic_pressure_feedback(self):
        self.check_boundaries(device_pool)

    def check_boundaries(self, open_pair):
        for costs in (None, [25, 25]):
            with open_pair(nn.Linear(2, 1), shard_weights=[5, 3], rank_microbatches=[5, 3]) as pool:
                pool.nodes = [dict(host="local"), dict(host="worker")]
                monitor = pool.physical_memory(target=.70, window=2, hits=2, recovery_steps=2)
                opt = torch.optim.SGD(pool.parameters(), lr=.01)
                def capture(**kwargs):
                    return [snapshot("local", 400), snapshot("worker", next(used))]
                used = iter([400, 710, 710, 400, 400, 400])
                with patch.object(pool, "memory_stats", side_effect=capture):
                    handle = monitor.bind(opt, item_bytes=costs)
                    recovered = 3 if costs else 2
                    for cap in [3, 2, 2, recovered, recovered]:
                        current = pool.rank_microbatches[1]
                        opt.zero_grad(set_to_none=True)
                        pool(torch.ones(8, 2)).sum().backward()
                        expected = [[5], [3] if current == 3 else [2, 1]]
                        self.assertEqual(pool.last_batch["calls"][0]["physical_calls"], expected)
                        opt.step()
                        self.assertEqual(pool.rank_microbatches, (5, cap))
                        self.assertEqual(pool.last_shard_sizes, (5, 3))
                    handle.remove()
                    opt.zero_grad(set_to_none=True)
                    opt.step()

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_mps_full_and_tail_global_update(self):
        torch.manual_seed(42)
        initial = Encoder()
        x = torch.randn(24, 3, 4, 5, device="mps")
        native = deepcopy(initial).to("mps")
        with device_pool(initial, shard_weights=[14, 10], rank_microbatches=[7, 5]) as pool:
            for n, cap, chunks in ((24, [7, 5], [[7, 7], [5, 5]]), (23, [7, 5], [[7, 6], [5, 5]]),
                                   (24, [14, 10], [[14], [10]]), (23, [14, 10], [[13], [10]])):
                pool.set_rank_microbatches(cap)
                expected = update(native, x[:n], device_loss)
                actual = update(pool, x[:n], device_loss)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                self.assertEqual(pool.last_batch["calls"][0]["physical_calls"], chunks)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_mps_cross_shard_pairs_after_local_repartition(self):
        torch.manual_seed(7)
        initial = nn.Sequential(nn.Linear(4, 5), nn.Tanh())
        native = deepcopy(initial).to("mps")
        with device_pool(initial, shard_weights=[5, 3], rank_microbatches=[5, 2]) as pool:
            for widths in ([5, 2], [3, 3], [5, 3]):
                pool.set_rank_microbatches(widths)
                x = torch.randn(8, 4, device="mps")
                def one(net):
                    inp = x.detach().requires_grad_()
                    opt = torch.optim.AdamW(net.parameters(), lr=.001)
                    opt.zero_grad(set_to_none=True)
                    y = net(inp)
                    loss = (y[::2]-y[1::2]).square().mean() + (y @ y.T).mean()
                    loss.backward()
                    opt.step()
                    return y, loss, inp.grad, [p.grad for p in net.parameters()], list(net.parameters()), opt.state_dict()
                torch.testing.assert_close(one(pool), one(native), rtol=1e-4, atol=1e-5)
                self.assertEqual(pool.last_shard_sizes, (5, 3))
