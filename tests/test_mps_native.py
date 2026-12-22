"""Small controls for the standalone, opt-in native MPS workarounds."""
import os
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lulouchi.misc import mps_native as native


class NativeWorkarounds(unittest.TestCase):
    def test_cpu_double_preserves_grad_and_precision(self):
        x = torch.tensor([.125, .25], requires_grad=True)
        y = native.cpu_double(x)
        self.assertEqual((y.device.type, y.dtype), ("cpu", torch.float64))
        y.square().sum().backward()
        torch.testing.assert_close(x.grad, 2*x)

    def test_shape_bound_is_explicit_and_separate_from_row_limit(self):
        cap = native.attention_micro
        self.assertEqual(cap(9, 4, 8, element_budget=1024), 4)
        self.assertEqual(cap(3, 4, 8, element_budget=1024), 3)
        with self.assertRaises(ValueError):
            cap(9, 4, 8, element_budget=255)
        for tokens in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                cap(9, 4, tokens, element_budget=1024)

    def test_diagnostic_fails_closed(self):
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            self.assertEqual(native.run()[1], 2)
        self.assertEqual(native.classify({}), 2)
        keys = ("smooth_l1_copy_x0_y0 smooth_l1_copy_x1_y0 smooth_l1_copy_x0_y1 smooth_l1_copy_x1_y1 "
                "scoped_smooth_l1 frozen_bn_nchw frozen_bn_channels_last encoder_nchw encoder_channels_last "
                "cpu_then_double combined_copy_cast trilinear_2x bilinear_2x")
        rows = {k: dict(result="matched") for k in keys.split()}
        rows.update(mask_count=dict(status="matched_fixture"), linear_rows=dict(status="matched_fixture"))
        self.assertEqual(native.classify(rows), 0)
        rows["mask_count"]["status"] = "mismatch"
        self.assertEqual(native.classify(rows), 1)
        rows["cpu_then_double"]["result"] = "failed"
        self.assertEqual(native.classify(rows), 2)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_real_mps_noncontiguous_operands_keep_global_seeds_and_beta(self):
        x = torch.arange(40, dtype=torch.float32).view(8, 5).div(32).requires_grad_()
        y = torch.linspace(.1, .7, 4)
        device_x = x.detach().to("mps").requires_grad_()
        device_y = y.to("mps").expand(8, 4)
        for reduction in ("none", "mean", "sum"):
            options = dict(beta=.375, reduction=reduction)
            reference = F.smooth_l1_loss(x[:, :4], y.expand(8, 4), **options)
            actual = native.smooth_l1_loss(device_x[:, :4], device_y, **options)
            expected, = torch.autograd.grad(reference.sum(), x)
            observed, = torch.autograd.grad(actual.sum(), device_x)
            torch.testing.assert_close(actual.cpu(), reference)
            torch.testing.assert_close(observed.cpu(), expected)
            torch.testing.assert_close(native.cpu_double(device_x.detach()), x.detach().double())
            self.assertEqual(device_y.stride(), (0, 1))
