"""Prepared BatchNorm packet and merge semantics on CPU and MPS."""
from concurrent.futures import Future
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from lulouchi.fixed_training import ActiveGroup, Replica, _merge_bn_buffers
from lulouchi.wire import receive, send


def replica(model):
    node = Replica.__new__(Replica)
    node.model = model
    node.bn = dict(model.items())
    node.params = []
    node.prepared = True
    node.spec = SimpleNamespace(checked=False)
    node.precision = "fp32"
    node.audit_positions = False
    return node


def model(momentum=.2):
    layers = nn.ModuleDict({name: nn.BatchNorm1d(2, momentum=momentum, affine=False)
                            for name in ("once", "reused", "conditional", "frozen")})
    layers["frozen"].eval()
    for i, layer in enumerate(layers.values()):
        layer.num_batches_tracked.fill_(7 + i)
        layer.running_mean.fill_(i + .5)
        layer.running_var.fill_(i + 1)
    return layers


def apply_chunks(layers, chunks):
    for x in chunks:
        layers["once"](x)
        layers["reused"](x)
        layers["reused"](x * 2)
        if len(x) == 3:
            layers["conditional"](x)
        layers["frozen"](x)
    sizes = [len(x) for x in chunks]
    return dict(physical_calls=sizes, count=sum(sizes), loss_sum=0., gradient_delivery_s=.1)


def submit(fn, *args):
    future = Future()
    future.set_result(fn(*args))
    return future


class BatchNormBuffers(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_mps_merge_uses_per_layer_counts_including_frozen_and_reused(self):
        base = model().to("mps")
        local, worker, serial = (replica(deepcopy(base)) for _ in range(3))
        initial = local.buffers()
        x = (torch.arange(15*2, dtype=torch.float32).view(15, 2) / 8).to("mps")
        left, right = x[:8].split(4), x[8:].split(4)
        apply_chunks(local.model, left)
        apply_chunks(worker.model, right)
        apply_chunks(serial.model, left + right)
        _merge_bn_buffers(local.bn, initial, [worker.buffers()])
        torch.testing.assert_close(local.buffers(), serial.buffers(), rtol=2e-5, atol=2e-6)

    def test_two_workers_multiple_updates_and_uneven_tail(self):
        for momentum in (.2, 0., 1.):
            with self.subTest(momentum=momentum), patch.object(torch, "mps"):
                self.check_steps(momentum)

    def check_steps(self, momentum):
        serial = model(momentum)
        group = ActiveGroup.__new__(ActiveGroup)
        group.local = replica(deepcopy(serial))
        workers = [replica(deepcopy(serial)) for _ in range(2)]
        group.links = [Mock(), Mock()]
        group.pool = Mock()
        group.pool.submit.side_effect = submit
        group.remote_iterators = []

        def remote(packet, packed, index):
            wire = BytesIO()
            send(wire, packet)
            wire.seek(0)
            message = receive(wire)
            node = workers[index]
            node.load_packet(message)
            row = apply_chunks(node.model, chunks[index + 1])
            node.check_bn_config(message)
            return dict(row=row, buffers=node.buffers(), grads=[])

        for i, link in enumerate(group.links):
            link.step.side_effect = lambda packet, packed, i=i: remote(packet, packed, i)
        for shards, limits in (([8, 6, 7], [4, 2, 5]), ([7, 5, 6], [4, 3, 4])):
            group.shards, group.micro = shards, limits
            data = torch.arange(2 * sum(shards), dtype=torch.float32).reshape(-1, 2) / 10
            chunks = [part.split(width) for part, width in zip(data.split(shards), limits)]
            group.local.compute = lambda _: apply_chunks(group.local.model, chunks[0])
            result = group.backward()
            for rank, parts in zip(result["ranks"], chunks, strict=True):
                self.assertEqual(rank["physical_calls"], [len(x) for x in parts])
                apply_chunks(serial, parts)
            for name, layer in serial.items():
                actual = group.local.bn[name]
                self.assertEqual(actual.num_batches_tracked.item(), layer.num_batches_tracked.item())
                torch.testing.assert_close(actual.running_mean, layer.running_mean)
                torch.testing.assert_close(actual.running_var, layer.running_var)
        self.assertEqual(group.local.bn["frozen"].num_batches_tracked.item(), 10)

    def test_unsplit_local_call_keeps_native_buffer_updates(self):
        group = ActiveGroup.__new__(ActiveGroup)
        group.links, group.shards, group.micro = [], [5], [5]
        group.local = replica(model())
        chunks = [torch.arange(10.).reshape(5, 2)]
        group.local.compute = lambda _: apply_chunks(group.local.model, chunks)
        serial = model()
        apply_chunks(serial, chunks)
        with patch.object(torch, "mps"), patch.object(group.local, "buffers") as snapshot:
            group.backward()
            snapshot.assert_not_called()
        torch.testing.assert_close(group.local.model.state_dict(), serial.state_dict())

    def test_packet_is_an_independent_snapshot_and_older_messages_still_load(self):
        group = ActiveGroup.__new__(ActiveGroup)
        group.local = replica(model())
        group.links = []
        packet = group.model_packet(force=True)
        initial = deepcopy(group.local.model)
        for layer in group.local.bn.values():
            layer.running_mean.add_(100)
            layer.running_var.mul_(3)
            layer.num_batches_tracked.add_(1)
        packet.pop("bn_config")
        group.local.load_packet(packet)
        torch.testing.assert_close(group.local.model.state_dict(), initial.state_dict())

    def test_worker_mode_or_momentum_mismatch_fails_before_compute(self):
        group = ActiveGroup.__new__(ActiveGroup)
        group.local = replica(model())
        group.links = []
        for wrong in ("training", "momentum"):
            worker = replica(model())
            if wrong == "training":
                worker.bn["frozen"].train()
            else:
                worker.bn["once"].momentum = .9
            with self.assertRaisesRegex(RuntimeError, "training mode or momentum"):
                worker.load_packet(group.model_packet(force=True))

    def test_invalid_worker_count_never_partially_applies_a_previous_worker(self):
        local, first = replica(model()), replica(model())
        initial = local.buffers()
        apply_chunks(first.model, [torch.arange(6.).reshape(3, 2)])
        for bad in (None, 8, torch.tensor(6), torch.tensor(8.), torch.tensor(True),
                    torch.tensor([8]), torch.tensor(8, dtype=torch.int32)):
            state = local.buffers()
            state["once"] = (*state["once"][:2], bad)
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "BatchNorm count"):
                _merge_bn_buffers(local.bn, initial, [first.buffers(), state])
            torch.testing.assert_close(local.buffers(), initial)

    def test_reject_missing_layers_and_unexplained_changes(self):
        local = replica(model())
        for change in ("missing", "incomplete", "frozen", "no_updates", "shape"):
            state = local.buffers()
            if change == "missing":
                del state["once"]
            elif change == "incomplete":
                state["once"] = state["once"][:2]
            elif change == "frozen":
                state["frozen"][2].add_(1)
            elif change == "no_updates":
                state["conditional"][0].add_(1)
            else:
                state["once"] = (torch.zeros(1), *state["once"][1:])
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "BatchNorm"):
                _merge_bn_buffers(local.bn, local.buffers(), [state])
