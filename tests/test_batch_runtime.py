"""Small synthetic CPU regressions for real training integration cases."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
from io import BytesIO
import unittest

import torch
from torch import nn

from lulouchi.batch_tree import compact_wire_tensor, tensor_layouts, vector_jacobian
from lulouchi.core.plan import microbatch_layout
from lulouchi.core.torch import parallelize, split_batch
from lulouchi.wire import pack_tensors
from lulouchi.monitoring.metrics_log import MetricsLog
from tests.cpu_worker import cpu_worker
from tests.fixture_encoder import Encoder, PlanModel


@contextmanager
def native_pool(module, *, gradient_replay=False, **options):
    worker = dict(host="loopback.invalid", python=sys.executable)
    config = dict(cluster=dict(workers=[worker], **options),
                  training=dict(profile_steps=True, profile_layouts=True, gradient_replay=gradient_replay))
    with tempfile.TemporaryDirectory() as tmp, cpu_worker():
        path = Path(tmp) / "pool.json"
        path.write_text(json.dumps(config))
        with parallelize(module, path) as pool:
            yield pool


def update(model, x, objective):
    x = x.detach().requires_grad_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    output = model(x)
    loss = objective(output["views"])
    loss.backward()
    gradients = [p.grad for p in model.parameters()]
    optimizer.step()
    source = getattr(model, "module", model)
    return output, loss.detach(), x.grad, gradients, source.state_dict(), optimizer.state_dict()


def global_loss(y):
    sliced = y[:, :4]
    return nn.functional.smooth_l1_loss(sliced, (1 + .25 * sliced.mean(0)).expand_as(sliced))


def paired_loss(y):
    # Both adjacent pairs and all non-self comparisons cross the rank boundary.
    labels = torch.arange(8) // 4
    positive = labels[:, None] == labels[None, :]
    diagonal = torch.eye(8, dtype=torch.bool)
    scores = (y @ y.T).masked_fill(diagonal, -1e4).log_softmax(1)
    return -scores[positive & ~diagonal].mean() + (y[1::2] - y[::2]).square().mean()


class RuntimeTests(unittest.TestCase):
    def test_prefetched_parent_storage_does_not_cross_wire(self):
        parent = torch.arange(48 * 46, dtype=torch.int64).reshape(48, 46)
        left, assigned = split_batch(parent[:24], 2, [14, 10])
        self.assertEqual((left.size(0), assigned.size(0)), (14, 10))
        self.assertTrue(assigned.is_contiguous())
        self.assertEqual(assigned.untyped_storage().nbytes(), 17664)
        wire = compact_wire_tensor(assigned)
        self.assertEqual(wire.storage_offset(), 0)
        self.assertEqual(wire.untyped_storage().nbytes(), 3680)
        torch.testing.assert_close(wire, assigned)
        buf = BytesIO()
        torch.save(wire, buf)
        buf.seek(0)
        received = torch.load(buf, weights_only=True)
        self.assertEqual(received.untyped_storage().nbytes(), 3680)
        torch.testing.assert_close(received, assigned)
        self.assertEqual(compact_wire_tensor(wire).data_ptr(), wire.data_ptr())

    def test_split_and_wide_preserve_batch_coupled_loss_and_optimizer(self):
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 1)
                self.bn = nn.BatchNorm2d(4).eval().requires_grad_(False)
                self.head = nn.Linear(4, 5)

            def forward(self, x):
                return self.head(self.bn(self.conv(x)).mean((2, 3)))

        torch.manual_seed(719)
        init = Tiny().to(memory_format=torch.channels_last)
        for count in (24, 23):
            x = torch.randn(count, 3, 4, 6).to(memory_format=torch.channels_last)
            expected_calls = {24: [[7, 5], [7, 5]], 23: [[7, 5], [6, 5]]}
            outputs = []
            for micros in ([7, 5], [14, 10]):
                model = deepcopy(init)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                sizes, caps = microbatch_layout(dict(batch=24, shares=[14, 10], micro=micros), count)
                self.assertEqual(sizes, [14, 10] if count == 24 else [13, 10])
                actual = []
                # Produce physical chunks per rank, then restore global sample order.
                by_rank = [[], []]
                for i in range(max((n+m-1)//m for n,m in zip(sizes,caps))):
                    actual.append([max(0, min(cap, size-i*cap)) for size, cap in zip(sizes, caps)])
                    for j, (part, cap, n) in enumerate(zip(x.split(sizes), caps, actual[-1])):
                        if n:
                            by_rank[j].append(model(part[i*cap:i*cap+n]))
                self.assertEqual(actual, expected_calls[count] if micros == [7, 5] else [sizes])
                pieces = [item for rank in by_rank for item in rank]
                y = torch.cat(pieces)[:, :4]
                self.assertFalse(tensor_layouts([y])[0]["contiguous"])
                # A global objective depends on other samples, not on shard-local means.
                loss = torch.nn.functional.smooth_l1_loss(y, 1.0 + y.mean(0).mul(0.25).expand_as(y))
                params = tuple(model.parameters())
                grads = vector_jacobian([loss], params, [torch.ones_like(loss)])
                for p, grad in zip(params, grads):
                    p.grad = grad
                optimizer.step()
                outputs.append((loss.detach(), grads, model.state_dict()))
            torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)

    def test_ordered_pairs_across_unequal_ranks(self):
        torch.manual_seed(9)
        model = Encoder().to(memory_format=torch.channels_last)
        x = torch.randn(8, 3, 4, 5).to(memory_format=torch.channels_last)
        expected = update(deepcopy(model), x, paired_loss)
        with native_pool(model, shard_weights=[5, 3]) as pool:
            actual = update(pool, x, paired_loss)
            self.assertEqual(pool.last_shard_sizes, (5, 3))
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            self.assertTrue(pool.last_layouts["workers"][0]["layout"]["input"][0]["channels_last"])
            self.assertEqual(pool.last_layouts["workers"][0]["gradient_seeds"][0]["shape"], (3, 5))
            self.assertIsNone(pool.last_layouts["workers"][0]["gradient_seeds"][1])
            pool.profile_layouts = pool.profile_steps = False
            with torch.no_grad():
                pool(x)
            self.assertEqual(pool.last_layouts, {})
            self.assertEqual(pool.last_timings, {})

    def test_config_only_split_preserves_global_order_and_adam_state(self):
        torch.manual_seed(31)
        model = Encoder()
        x = torch.randn(24, 3, 5, 4).transpose(2, 3)
        for limits in ([7, 5], [14, 10]):
            reference = deepcopy(model)
            with native_pool(deepcopy(model), microbatch_limits=limits) as pool:
                for count in (24, 23):
                    expected = update(reference, x[:count], global_loss)
                    actual = update(pool, x[:count], global_loss)
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                    batch = pool.last_batch
                    self.assertEqual(batch["logical_batch"], count)
                    sizes = [(7, 5), (count-17, 5)] if limits[0] == 7 else [(count-10, 10)]
                    self.assertEqual([c["sizes"] for c in batch["calls"]], sizes)
                    self.assertEqual([c["start"] for c in batch["calls"]], [0, 12] if len(sizes)==2 else [0])
                    for call in batch["calls"]:
                        timings = call["timings"]
                        for phase in ("forward", "backward"):
                            self.assertGreaterEqual(timings[phase + "_join_s"], 0)
                            self.assertGreater(timings[phase + "_rpc"][0]["sent_bytes"], 0)
                            self.assertEqual(len(timings[phase + "_ready_s"]), 2)
                            self.assertEqual(min(timings[phase + "_wait_s"]), 0)
                        self.assertIn("gradient_seeds", call["layouts"])
                    self.assertFalse(actual[0]["views"][:, :4].is_contiguous())

    def test_plan_only_transport_receipt_and_large_plan(self):
        parent = torch.arange(48*2*46, dtype=torch.int32).reshape(48, 2, 46)
        with native_pool(PlanModel(), plan_columns=46, shard_weights=[14, 10]) as pool:
            for bad in (parent.float(), parent[:, :, :-1], torch.zeros(8, 3, 4, 4)):
                with self.assertRaisesRegex(ValueError, "integer plan"):
                    pool(bad)
            with self.assertRaises(ValueError):
                pool(parent, image=torch.zeros(48, 3, 4, 4))
            for n in (24, 144):
                plan = parent[:n] if n == 24 else parent.repeat(3, 1, 1)
                out = pool(plan)
                torch.testing.assert_close(out, PlanModel()(plan))
                diag = pool.last_layouts
                sent = diag["sent"][0]
                self.assertEqual(diag["shards"][1][0]["storage_bytes"], plan.untyped_storage().nbytes())
                self.assertEqual(sent["input_bytes"], pool.last_shard_sizes[1]*2*46*4)
                self.assertEqual(sent["tensors"][0]["storage_bytes"], sent["input_bytes"])
                self.assertEqual(sent["tensors"][0]["offset"], 0)
                worker = diag["workers"][0]["layout"]
                self.assertEqual(sent["tensors"], worker["received"])
                self.assertEqual(worker["input"], worker["received"])
                self.assertEqual(diag["gather_inputs"][0][1], worker["sent"][0])
                self.assertEqual(diag["output"][0]["shape"], (n, 1))
                self.assertEqual(set(worker["output"][0]), {"shape", "stride", "offset", "storage_bytes",
                                                               "dtype", "device", "contiguous", "channels_last"})
                json.dumps(diag)

    def test_zero_offset_and_gradient_buckets_drop_parent_storage(self):
        parent = torch.arange(10000.)
        for view in (parent[:20], parent[400:420], parent[::4]):
            wire = compact_wire_tensor(view)
            self.assertEqual(wire.untyped_storage().nbytes(), view.numel()*4)
            torch.testing.assert_close(wire, view)
            bucket = pack_tensors([view])[0][-1]
            self.assertEqual(bucket.untyped_storage().nbytes(), view.numel()*4)

    def test_existing_run_log_tracks_each_outstanding_call(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, LULOUCHI_RUN_DIR=folder):
            with native_pool(nn.Linear(3, 2), microbatch_limits=[2, 1]) as pool:
                pool(torch.randn(6, 3)).sum().backward()
                store = MetricsLog(Path(folder) / "training.sqlite3", read_only=True)
                [forward] = store.latest("pool-forward")
                self.assertEqual(forward["logical_batch"], 6)
                backwards = store.latest("pool-backward")
                self.assertEqual(sorted(r["index"] for r in backwards), [0, 1])
                self.assertTrue(all(r["id"] == forward["id"] for r in backwards))
                self.assertTrue(all("gradient_seeds" in r["layouts"] for r in backwards))
