"""Synthetic forward and input-gradient checks for the opt-in 3D resize."""
import os
import unittest

import torch
from torch.nn import functional as F

from lulouchi.misc.mps_resize import trilinear_2x


class TrilinearResizeTests(unittest.TestCase):
    def compare(self, device, shape=(2, 3, 5, 7, 9), transpose=False):
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(shape, generator=rng, dtype=torch.float32)
        if transpose:
            x = x.transpose(-2, -1)
        x.requires_grad_()
        reference = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        seed = torch.randn(reference.shape, generator=rng, dtype=torch.float32)
        expected_grad, = torch.autograd.grad(reference, x, seed)

        replica = x.detach().to(device).requires_grad_()
        actual = trilinear_2x(replica)
        self.assertEqual(actual.device, replica.device)
        self.assertEqual(actual.dtype, torch.float32)
        grad, = torch.autograd.grad(actual, replica, seed.to(device))
        torch.testing.assert_close(actual.detach().cpu(), reference.detach(), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(grad.cpu(), expected_grad, atol=1e-5, rtol=1e-5)

    def test_cpu_output_and_input_gradient(self):
        self.compare("cpu")
        self.compare("cpu", (1, 2, 1, 4, 3), transpose=True)
        self.compare("cpu", (2, 1, 4, 1, 1))

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    @unittest.skipIf(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1", "requires CPU fallback disabled")
    def test_mps_output_and_input_gradient(self):
        self.compare("mps")

    def test_reject_unsupported_inputs_and_options(self):
        for shape in ((1, 3, 4, 5), (1, 1, 1, 1, 1, 1), (1, 1, 0, 2, 2)):
            with self.assertRaises(ValueError):
                trilinear_2x(torch.empty(shape))
        for dtype in (torch.float16, torch.bfloat16, torch.float64, torch.int32):
            with self.assertRaises(TypeError):
                trilinear_2x(torch.ones((1, 1, 2, 3, 4), dtype=dtype))
        with self.assertRaises(TypeError):
            trilinear_2x(torch.ones(1, 1, 2, 3, 4), align_corners=True)
