"""Explicit row plans use the native pool and leave subsequent dispatches alone."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from lulouchi import parallelize
from lulouchi.batch_tree import compact_wire_tensor, rank_forward
from lulouchi.misc.sharding import manual_forward
from tests.cpu_worker import cpu_worker


class ManualShardingTests(unittest.TestCase):
    def test_requested_rows_global_loss_and_update(self):
        class Heads(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([[.5, -.25], [.75, .5], [-.5, .25]]))

            def forward(self, x, *, extra, scale):
                y = (x @ self.weight + extra["offset"]) * scale
                return y, dict(square=y.square(), source=x.detach())

        def step(model, pool=None):
            x = (torch.arange(21.).reshape(3, 7).T / 10).requires_grad_()
            offset = torch.linspace(-1, 1, 14).reshape(7, 2).requires_grad_()
            kwargs = dict(extra={"offset": offset}, scale=.75)
            opt = torch.optim.SGD(model.parameters(), lr=.05)
            opt.zero_grad(set_to_none=True)
            if pool is None:
                output = model(x, **kwargs)
            else:
                rows = [torch.tensor([5, 1, 4], dtype=torch.int32), torch.tensor([0, 6, 2, 3])]
                with patch("lulouchi.core.torch.rank_forward", wraps=rank_forward) as local, \
                        patch("lulouchi.core.torch.compact_wire_tensor", wraps=compact_wire_tensor) as wire:
                    output = manual_forward(pool, rows, x, **kwargs)
                torch.testing.assert_close(local.call_args.args[1][0], x[rows[0]])
                remote, bias = wire.call_args_list
                torch.testing.assert_close(remote.args[0], x[rows[1]])
                torch.testing.assert_close(bias.args[0], offset[rows[1]])
                call, = pool.last_batch["calls"]
                self.assertEqual(call["physical_calls"], [[2, 1], [3, 1]])
                self.assertEqual(pool.shard_weights, [4, 3])
                self.assertEqual(pool.rank_microbatches, (2, 3))
                # The first graph must retain its own assignment through a later call.
                with torch.no_grad():
                    torch.testing.assert_close(pool(x, **kwargs), output)
                    self.assertEqual(pool.last_shard_sizes, (4, 3))
            y, heads = output
            self.assertFalse(heads["source"].requires_grad)
            loss = (y[1:] - y[:-1]).square().mean() + heads["square"].mean()
            loss.backward()
            if pool is not None:
                self.assertEqual("replay" in call, pool.gradient_replay)
                if pool.gradient_replay:
                    self.assertEqual(call["replay"]["recomputed"], call["physical_calls"])
            opt.step()
            return output, loss, x.grad, offset.grad, model.weight.grad, model.weight.detach().clone()

        model = Heads()
        reference = deepcopy(model)
        worker = dict(host="loopback.invalid", python=sys.executable)
        cluster = dict(workers=[worker], shard_weights=[4, 3], rank_microbatches=[2, 3])
        with tempfile.TemporaryDirectory() as folder, cpu_worker():
            path = Path(folder) / "pool.json"
            path.write_text(json.dumps(dict(cluster=cluster)))
            with parallelize(model, path) as pool:
                for replay in (False, True):
                    with self.subTest(replay=replay):
                        pool.gradient_replay = replay
                        torch.testing.assert_close(step(model, pool), step(reference))

    def test_only_a_short_tail_can_leave_trailing_ranks_idle(self):
        x = torch.arange(4.).reshape(2, 2)
        pool = Mock(nodes=[{}, {}, {}], shard_weights=None,
                    microbatch_limits=None, rank_microbatches=None)
        pool.side_effect = lambda rows: rows
        pool.last_batch = dict(calls=[dict(sizes=(1, 1))])
        torch.testing.assert_close(manual_forward(pool, [[1], [0], []], x), x)
        torch.testing.assert_close(pool.call_args.args[0], x.flip(0))
        self.assertIs(manual_forward(pool, [[0], [1], []], x), x)
        self.assertIsNone(pool.shard_weights)
        pool.reset_mock()
        for plan in ([[0], [1]], [[], [0], [1]], [[0], [], [1]], [[0, 1], [], []],
                     [[0], [0], []], [[0], [2], []], [[0], [-1], []], [[False], [1], []],
                     [[0.], [1], []], [torch.tensor([0.]), [1], []], [torch.tensor([[0]]), [1], []]):
            with self.subTest(plan=plan), self.assertRaises((ValueError, TypeError)):
                manual_forward(pool, plan, x)
        with self.assertRaises((ValueError, TypeError)):
            manual_forward(pool, [[0], [1, 2], []], torch.ones(3, 1))
        with self.assertRaises((ValueError, TypeError)):
            manual_forward(pool, [[0], [1], [2]], torch.ones(4, 1))
        pool.microbatch_limits = [1, 1, 1]
        with self.assertRaises((ValueError, TypeError)):
            manual_forward(pool, [[0], [1], []], x)
        pool.assert_not_called()

    def test_restore_configuration_on_error_or_wrong_receipt(self):
        pool = Mock(nodes=[{}, {}], shard_weights=[2, 1],
                    microbatch_limits=None, rank_microbatches=(1, 1))
        x = torch.arange(3.)
        pool.side_effect = [ArithmeticError(), x, x]
        mismatch = dict(calls=[dict(sizes=(2, 1))])
        for error, receipt in ((ArithmeticError, {}), (RuntimeError, mismatch), (RuntimeError, {})):
            pool.last_batch = receipt
            with self.assertRaises(error):
                manual_forward(pool, [[2], [0, 1]], x)
            self.assertEqual(pool.shard_weights, [2, 1])
            self.assertEqual(pool.rank_microbatches, (1, 1))
