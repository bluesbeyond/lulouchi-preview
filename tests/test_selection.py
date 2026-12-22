from copy import deepcopy
from itertools import permutations, product
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from lulouchi.misc.selection import GroupSampler, pair_indices
from tests.test_batch_runtime import native_pool


class SelectionTests(unittest.TestCase):
    def test_sampler_respects_external_order_repeats_and_incomplete_groups(self):
        batches = GroupSampler([2, 0], lambda group: [group, group, group + 1], size=3)
        self.assertEqual(len(batches), 2)
        self.assertEqual([r.tolist() for r in DataLoader(range(4), batch_sampler=batches)],
                         [[2, 2, 3], [0, 0, 1]])
        left, right, same = pair_indices([2, 2, 3], lambda a, b: a == b)
        self.assertEqual(int(same.sum()), 2)
        self.assertFalse((left == right).any())
        with self.assertRaises(ValueError):
            list(GroupSampler([0], lambda _: [1]*7, size=8))
        with self.assertRaises(ValueError):
            pair_indices([1, 2], lambda a, b: None)
        with self.assertRaises(TypeError):
            pair_indices([1, 2], lambda a, b: 1)

    def test_crossed_filters_are_user_choices(self):
        keys = list(product(range(2), repeat=3))
        for source, target, other in permutations(range(3)):
            a, b, pos = pair_indices(keys, lambda x,y: x[target] == y[target])
            self.assertEqual(len(a), 56)
            self.assertEqual(torch.bincount(a[pos]).tolist(), [3]*8)
            self.assertEqual(torch.bincount(a[~pos]).tolist(), [4]*8)
            for fixed, expected in [(False, 48), (True, 16)]:
                def choose(x, y):
                    change = x[other] != y[other]
                    match = x[source] == y[source]
                    keep = (match and change) if fixed else (not match or change)
                    return x[target] == y[target] if keep else None
                a, b, pos = pair_indices(keys, choose)
                self.assertEqual(len(pos), expected)
                self.assertEqual(int(pos.sum()), expected//2)

    def test_global_pair_loss_and_update_include_cross_rank_comparisons(self):
        keys = list(product(range(2), repeat=3))
        sampler = GroupSampler([0], lambda _: range(len(keys)), size=8)
        x, = DataLoader(torch.tensor(keys, dtype=torch.float32), batch_sampler=sampler)
        a, b, positive = pair_indices(keys, lambda u,v: u[0] == v[0])
        self.assertEqual(int(((a < 5) != (b < 5)).sum()), 30)

        def step(model):
            opt = torch.optim.AdamW(model.parameters(), lr=.001)
            out = model(x)
            distance = (out[a] - out[b]).square().sum(1)
            loss = (distance - (~positive).float()).square().mean()
            loss.backward()
            grads = [p.grad.clone() for p in model.parameters()]
            opt.step()
            return out, loss, grads, [p.detach() for p in model.parameters()]

        torch.manual_seed(123)
        net = nn.Linear(3, 4, bias=False)
        expected = step(deepcopy(net))
        with native_pool(net, shard_weights=[5, 3]) as pool:
            torch.testing.assert_close(step(pool), expected, rtol=2e-5, atol=2e-6)
            self.assertEqual(pool.last_shard_sizes, (5, 3))
            self.assertEqual(len(pool.last_timings["remote_backward_s"]), 1)
