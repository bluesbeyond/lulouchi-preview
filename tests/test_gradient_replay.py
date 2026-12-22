"""Replay uses the ordinary pool and the real worker protocol, on CPU for regression."""
from contextlib import contextmanager
from copy import deepcopy
import gc
import json
from pathlib import Path
import tempfile
import unittest
import weakref

import torch
from torch import nn

from lulouchi import parallelize
from tests.cpu_worker import cpu_worker
from tests.fixture_encoder import Encoder
from tests.test_batch_runtime import global_loss, native_pool, paired_loss, update


@contextmanager
def local(model, replay=True):
    with tempfile.TemporaryDirectory() as folder, cpu_worker():
        path = Path(folder) / "test.json"
        path.write_text(json.dumps(dict(cluster=dict(workers=[]), training=dict(gradient_replay=replay))))
        with parallelize(model, path) as pool:
            yield pool


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_real_mps_replay_and_training_bn_on_one_mac(self):
        from unittest.mock import patch
        import sys
        from lulouchi.misc import replay_check as check
        from tests.test_rank_calls import device_pool

        model = check.make_model(torch)
        initial = check.snapshot(torch, model.state_dict())
        gold = deepcopy(model).to("mps")

        def sync(_):
            torch.mps.synchronize()

        with device_pool(model) as pool:
            pool.gradient_replay = True
            for n, weights, limits, expected in check.CASES:
                pool.shard_weights = weights
                pool.set_rank_microbatches(limits)
                reference = check.update(torch, gold, gold, initial, n, sync)
                current = check.update(torch, pool, pool.module, initial, n, sync)
                check.compare(torch, reference, current)
                check.receipt(pool, True, expected)
            check.check_training_bn(torch, pool)

        with tempfile.TemporaryDirectory() as tmp, patch("lulouchi.peer.ssh_args", return_value=["/bin/sh", "-c"]):
            path = Path(tmp) / "local.json"
            worker = dict(host="loopback.invalid", python=sys.executable)
            path.write_text(json.dumps(dict(
                cluster=dict(workers=[worker], shard_weights=[5, 3], rank_microbatches=[5, 2]),
                training=dict(gradient_replay=True))))
            check.check_full_batch_bn(torch, path)

    def test_global_objective_keeps_order_gradients_and_adamw(self):
        torch.manual_seed(73)
        init = Encoder()
        x = torch.randn(24, 3, 4, 5).transpose(2, 3)
        for count, weights, small, chunks in (
                (8, [5, 3], [3, 2], [[3, 2], [2, 1]]),
                (23, [14, 10], [7, 5], [[7, 6], [5, 5]]),
                (24, [14, 10], [7, 5], [[7, 7], [5, 5]])):
            objective = paired_loss if count == 8 else global_loss
            gold = update(deepcopy(init), x[:count], objective)
            with native_pool(deepcopy(init), shard_weights=weights, gradient_replay=True) as pool:
                self.assertTrue(pool.gradient_replay)
                for widths, expected in ((small, chunks), (weights, [[sum(c)] for c in chunks])):
                    pool.set_rank_microbatches(widths)
                    for use_replay in (False, True):
                        with self.subTest(rows=count, widths=widths, replay=use_replay):
                            pool.module.load_state_dict(init.state_dict())
                            pool.zero_grad(set_to_none=True)
                            pool.gradient_replay = use_replay
                            seen = []

                            def loss(y):
                                seen.append(len(y))
                                return objective(y)

                            actual = update(pool, x[:count], loss)
                            self.assertEqual(seen, [count])
                            torch.testing.assert_close(actual, gold, rtol=2e-5, atol=2e-6)
                            call, = pool.last_batch["calls"]
                            self.assertEqual(call["physical_calls"], expected)
                            self.assertEqual("replay" in call, use_replay)
                            if use_replay:
                                self.assertEqual(call["replay"], dict(captured=expected, recomputed=expected))
                            self.assertIsNone(call["layouts"]["workers"][0]["gradient_seeds"][1])

    def test_outstanding_calls_share_parameters_and_external_head(self):
        torch.manual_seed(31)
        model = nn.Linear(4, 2)
        head = nn.Linear(2, 1)
        original, original_head = deepcopy(model), deepcopy(head)
        x = torch.randn(23, 4, requires_grad=True)
        ref = x.detach().clone().requires_grad_()
        original_head(original(ref) + original(-ref)).square().mean().backward()
        with native_pool(model, microbatch_limits=[7, 5], gradient_replay=True) as pool:
            seen = []
            hook = model.weight.register_hook(lambda grad: seen.append(grad.clone()))
            first = pool(x)
            a = pool.last_batch
            pool.microbatch_limits = [14, 10]
            second = pool(-x)
            b = pool.last_batch
            head(first + second).square().mean().backward()
            hook.remove()
            self.assertEqual(len(seen), 1)
            torch.testing.assert_close(seen[0], original.weight.grad)
            self.assertEqual([c["replay"]["recomputed"] for c in a["calls"]], [[[7], [5]], [[6], [5]]])
            self.assertEqual(b["calls"][0]["replay"]["recomputed"], [[13], [10]])
            torch.testing.assert_close(x.grad, ref.grad)
            for left, right in [(head, original_head), (model, original)]:
                for p, q in zip(left.parameters(), right.parameters()):
                    torch.testing.assert_close(p.grad, q.grad)

    def test_integer_input_unused_parameters_detached_heads_and_no_grad(self):
        class Lookup(nn.Module):
            def __init__(self):
                super().__init__()
                self.lookup = nn.Embedding(12, 3)
                self.other = nn.Linear(3, 3)

            def forward(self, rows, *, scale):
                z = self.lookup(rows) * scale
                return z, dict(ids=rows, unused=self.other(z), teacher=z.detach(), label="all")

        model = Lookup()
        ids = torch.arange(8)
        with native_pool(model, shard_weights=[5, 3], rank_microbatches=[5, 2], gradient_replay=True) as pool:
            out, aux = pool(ids, scale=2.)
            self.assertFalse(aux["teacher"].requires_grad)
            self.assertTrue(aux["unused"].requires_grad)
            torch.testing.assert_close(aux["ids"], ids)
            out.sum().backward()
            self.assertIsNone(model.other.weight.grad)
            torch.testing.assert_close(model.lookup.weight.grad[:8], torch.full_like(out, 2.))
            with torch.no_grad():
                y, _ = pool(ids, scale=2.)
                torch.testing.assert_close(y, out)
                self.assertNotIn("replay", pool.last_batch["calls"][0])

    def test_training_bn_fails_before_mutation_even_on_one_row(self):
        model = nn.BatchNorm1d(3)
        with native_pool(model, gradient_replay=True) as pool:
            before = deepcopy(model.state_dict())
            for n in (1, 8):
                with self.assertRaisesRegex(ValueError, "BatchNorm"):
                    pool(torch.randn(n, 3))
                torch.testing.assert_close(model.state_dict(), before)
            model.eval()
            pool(torch.randn(8, 3)).sum().backward()
            self.assertIsNotNone(model.weight.grad)
            torch.testing.assert_close(model.state_dict(), before)

    def test_reject_unsupported_modes(self):
        for layer in [nn.Dropout(), nn.Embedding(10, 2, max_norm=1.), nn.BatchNorm1d(2, track_running_stats=False).eval()]:
            with local(layer) as pool, self.assertRaises(ValueError):
                pool(torch.ones(1, 2))
        with self.assertRaisesRegex(ValueError, "boolean"), local(nn.Identity(), "false"):
            pass
        with local(nn.Identity()) as pool:
            pool.gradient_replay = 1
            with self.assertRaisesRegex(ValueError, "boolean"):
                pool(torch.ones(1, 2))

    def test_hook_added_after_forward_cannot_change_the_derivative(self):
        x = torch.ones(3, 2, requires_grad=True)
        with local(nn.Linear(2, 2)) as pool:
            y = pool(x)
            pool.module.register_forward_hook(lambda layer, inputs, z: z + (z - z.detach()))
            with self.assertRaisesRegex(ValueError, "hooks"):
                y.sum().backward()
            self.assertIsNone(x.grad)

    def test_state_changed_between_forward_and_backward(self):
        for mutate in ("mode", "weight"):
            with native_pool(nn.Linear(4, 2), gradient_replay=True) as pool:
                result = pool(torch.ones(8, 4))
                if mutate == "mode":
                    pool.module.eval()
                else:
                    with torch.no_grad():
                        pool.module.weight.add_(1)
                with self.assertRaises(RuntimeError):
                    result.sum().backward()
                self.assertIsNone(pool.module.weight.grad)
                self.assertTrue(pool._closed)

    def test_silent_buffer_changes_and_randomness_are_rejected(self):
        class Unsafe(nn.Module):
            def __init__(self, what):
                super().__init__()
                self.register_buffer("history", torch.zeros(()))
                self.what = what

            def forward(self, x):
                if self.what == "replace":
                    self.history = self.history + 1
                elif self.what == "mutate":
                    self.history.add_(1)
                else:
                    return x * torch.rand_like(x)
                return x

        for what in ("replace", "mutate", "random"):
            model = Unsafe(what)
            with self.subTest(what=what), local(model) as pool:
                with self.assertRaisesRegex(RuntimeError, "buffers|random"):
                    pool(torch.ones(3, 2))
                self.assertEqual(model.history.item(), 0)

    def test_different_recomputed_output_stops_backward(self):
        class Unstable(nn.Module):
            iteration = 0

            def forward(self, x):
                self.iteration += 1
                return x * self.iteration

        x = torch.ones(4, 2, requires_grad=True)
        with local(Unstable()) as pool:
            with self.assertRaisesRegex(RuntimeError, "different outputs"):
                pool(x).sum().backward()
        self.assertIsNone(x.grad)

    def test_activation_and_large_parent_are_released_before_backward(self):
        refs = []

        class Feature(nn.Module):
            def forward(self, x):
                h = x.sin()
                refs.append(weakref.ref(h))
                return h.square()[:, :1]

        x = torch.randn(3, 256, requires_grad=True)
        with local(Feature()) as pool:
            z = pool(x)
            gc.collect()
            self.assertIsNone(refs[0]())
            self.assertEqual(z.untyped_storage().nbytes(), z.numel() * z.element_size())
            z.sum().backward()
            self.assertEqual(len(refs), 2)
            torch.testing.assert_close(x.grad[:, :1], (2*x[:, :1]).sin())
            self.assertEqual(x.grad[:, 1:].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
