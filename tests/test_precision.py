"""Exercise precision selection through the coordinator and the packaged worker."""
import json
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from lulouchi import parallelize
from lulouchi import peer
from lulouchi.core.torch import selected_precision
from lulouchi.precision import check_precision
from lulouchi.prepare.qualification import context
from tests.cpu_worker import cpu_worker


class PrecisionTests(unittest.TestCase):
    def test_selection_and_probe_identity(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(selected_precision({}), "fp32")
            self.assertEqual(selected_precision({"training": {"precision": "bf16"}}), "bf16")
            with patch.dict("os.environ", {"LULOUCHI_TRAIN_PRECISION": "bf16"}):
                self.assertEqual(selected_precision({}), "bf16")
                self.assertEqual(selected_precision({}, "fp32"), "fp32")
            with self.assertRaisesRegex(ValueError, "fp32 or bf16"):
                selected_precision({}, "fp16")
        self.assertEqual(context({}, 8), context({"precision": "fp32"}, 8))
        self.assertNotEqual(context({}, 8), context({"precision": "bf16"}, 8))
        with self.assertRaisesRegex(ValueError, "FP32 model parameters"):
            check_precision("bf16", torch.nn.Linear(2, 1).half())

    def roundtrip(self):
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(.5)
        x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
        worker = {"host": "local-test-worker", "python": sys.executable}
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "pool.json"
            config.write_text(json.dumps({"cluster": {"workers": [worker]}}))
            with parallelize(model, config, precision="bf16") as pool:
                self.assertEqual([node["precision"] for node in pool.nodes], ["bf16", "bf16"])
                out = pool(x)
                self.assertEqual(out.dtype, torch.bfloat16)
                torch.testing.assert_close(out.cpu().float(), x.sum(1, keepdim=True) * .5)
                self.assertEqual(pool.last_shard_sizes, (2, 1))
                out.float().sum().backward()
                self.assertEqual(model.weight.dtype, torch.float32)
                self.assertEqual(model.weight.grad.dtype, torch.float32)
                torch.testing.assert_close(model.weight.grad.cpu(), x.sum(0, keepdim=True))
                with torch.no_grad(), torch.autocast("mps", torch.bfloat16):
                    pool.eval()
                    self.assertEqual(pool(x).dtype, torch.float32)

    def test_bf16_roundtrip_through_real_worker_protocol_on_cpu(self):
        with cpu_worker():
            self.roundtrip()

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_same_worker_roundtrip_on_mps(self):
        with patch.object(peer, "ssh_args", return_value=["/bin/sh", "-c"]):
            self.roundtrip()
