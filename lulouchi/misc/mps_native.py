"""Run the historical native MPS fixtures on one idle Mac. See mps-native.md."""
import json
import os
import platform
import tempfile

import torch
from torch.nn import functional as F

from . import mask_count, mps_layout, mps_linear_rows
from .mps_resize import trilinear_2x


def cpu_double(tensor):
    """Move to CPU before casting. Preserve autograd unless the caller detached."""
    return tensor.cpu().double()


def smooth_l1_loss(input, target, *args, **kwargs):
    """Materialize just these MPS loss operands. Retain the caller's beta and reduction."""
    if input.device.type == "mps" and target.device == input.device and input.shape == target.shape:
        input, target = input.contiguous(), target.contiguous()
    return F.smooth_l1_loss(input, target, *args, **kwargs)


def attention_micro(requested, heads, tokens, *, element_budget):
    """Apply an explicit per-call budget for a dense B x H x T x T attention matrix."""
    if not all(type(n) is int and n > 0 for n in (requested, heads, tokens, element_budget)):
        raise ValueError("Widths, heads, tokens and budget must be positive integers")
    width = element_budget // (heads * tokens * tokens)
    if not width:
        raise ValueError("A single sample exceeds the attention budget")
    return min(width, requested)


def _resize(fn):
    gen = torch.Generator().manual_seed(251)
    ref = torch.randn((2, 3, 5, 7, 9), generator=gen, requires_grad=True)
    out = F.interpolate(ref, scale_factor=2, mode="trilinear", align_corners=False)
    seed = torch.randn(out.shape, generator=gen)
    x = ref.detach().to("mps").requires_grad_()
    pred = fn(x)
    torch.testing.assert_close(pred.cpu(), out.detach(), rtol=1e-5, atol=3e-6)
    grad, = torch.autograd.grad(pred, x, seed.to("mps"))
    expected, = torch.autograd.grad(out, ref, seed)
    torch.testing.assert_close(grad.cpu(), expected, rtol=1e-5, atol=3e-6)
    return dict(result="matched")


def _transfer(fn):
    ref = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 8
    moved = fn(ref.to("mps"))
    torch.testing.assert_close(moved, ref.double(), rtol=0., atol=0.)
    return dict(result="matched")


def _probe(fn, *args):
    try:
        return fn(*args)
    except (RuntimeError, TypeError, ValueError, AssertionError, ImportError, OSError) as exc:
        # No exception messages, hostnames, user paths or tensor data in the report.
        return dict(result="failed", reason=type(exc).__name__)


def _rows():
    with tempfile.TemporaryDirectory() as tmp:
        row = mps_linear_rows.qualify(tmp)
    return {k: row[k] for k in ("status", "row_limit", "checks") if k in row}


def _mask():
    return {k: v for k, v in mask_count.verify().items() if k != "reason"}


def classify(checks):
    """Exit 1 denotes a reproduced native problem with a passing narrow control."""
    controls = ("smooth_l1_copy_x1_y1", "frozen_bn_nchw", "encoder_nchw",
                "cpu_then_double", "bilinear_2x", "scoped_smooth_l1")
    native = ("smooth_l1_copy_x0_y0", "smooth_l1_copy_x0_y1", "smooth_l1_copy_x1_y0",
              "frozen_bn_channels_last", "encoder_channels_last", "combined_copy_cast", "trilinear_2x")
    if any(checks.get(k, {}).get("result") != "matched" for k in controls):
        return 2
    counts = [checks.get(k, {}).get("status") for k in ("mask_count", "linear_rows")]
    statuses = [checks.get(k, {}).get("result") for k in native]
    if (any(s not in ("matched_fixture", "mismatch") for s in counts)
            or any(s not in ("matched", "failed") for s in statuses)):
        return 2
    for key in native:
        if checks[key]["result"] != "failed":
            continue
        # A failed allocation or an unexpected backend exception does not
        # qualify as a reproduced numerical or layout problem.
        allowed = ("stride", "gradient_mismatch")
        if key == "combined_copy_cast":
            allowed = ("TypeError",)
        elif key == "trilinear_2x":
            allowed = ("NotImplementedError", "AssertionError")
        if checks[key].get("reason") not in allowed:
            return 2
    return int("mismatch" in counts or "failed" in statuses)


def run():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        return dict(status="disable_fallback_and_restart_checker"), 2
    if not torch.backends.mps.is_available():
        return dict(status="mps_unavailable"), 2
    checks = {row["case"]: row for row in mps_layout.cases()}
    checks["scoped_smooth_l1"] = mps_layout.check(
        "scoped_smooth_l1", lambda: mps_layout.loss_inputs(False, False, smooth_l1_loss))
    checks["combined_copy_cast"] = _probe(_transfer, lambda x: x.to(device="cpu", dtype=torch.float64))
    checks["cpu_then_double"] = _probe(_transfer, cpu_double)
    for name, fn in (("trilinear_2x", lambda x: F.interpolate(
            x, scale_factor=2, mode="trilinear", align_corners=False)), ("bilinear_2x", trilinear_2x)):
        checks[name] = _probe(_resize, fn)
    checks["mask_count"] = _probe(_mask)
    checks["linear_rows"] = _probe(_rows)
    code = classify(checks)
    return dict(torch=str(torch.__version__), macos=platform.mac_ver()[0], checks=checks,
                status=("matched_fixtures", "review_native_failures", "unresolved")[code]), code


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report, code = run()
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
