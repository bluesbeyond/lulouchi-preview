"""CPU fixtures for the optional DETR example policy."""
import unittest

import torch

from examples.native_training.detr_check_numerics import matches_agree
from examples.native_training.detr_resident import PerImageMatcher


class MatchingTests(unittest.TestCase):
    def test_matcher_is_independent_of_shard_width(self):
        class Matcher(torch.nn.Module):
            def forward(self, outputs, targets):
                assert len(targets) == len(outputs["pred_logits"]) == 1
                assert not torch.is_grad_enabled()
                assert outputs["pred_boxes"].device.type == "cpu"
                return [targets[0]["labels"].tolist()]

        matcher = PerImageMatcher(Matcher())
        outputs = {"pred_logits": torch.ones(3, 2, 4, requires_grad=True),
                   "pred_boxes": torch.rand(3, 2, 4)}
        labels = [{"labels": torch.arange(n), "boxes": torch.rand(n, 4)} for n in (0, 1, 2)]
        self.assertEqual(matcher(outputs, labels), [[], [0], [0, 1]])
        self.assertTrue(outputs["pred_logits"].requires_grad)
        with self.assertRaises(ValueError):
            matcher(outputs, labels[:2])

    def test_small_loss_cannot_hide_changed_assignment(self):
        clean = {"assignments_different": []}
        bad = {"assignments_different": [{"output": 1}], "loss_abs": {"loss_ce": 0.}}
        for full, split, expected in ((clean, clean, True), (bad, clean, False), (clean, bad, False)):
            self.assertEqual(matches_agree(dict(cpu_vs_device=full, device_full_vs_micro=split)), expected)
