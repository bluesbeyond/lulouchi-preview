"""Precision selection shared by the coordinator and MPS workers."""
from contextlib import nullcontext


MODES = ("fp32", "bf16")


def precision_mode(value):
    if value not in MODES:
        raise ValueError("Precision must be fp32 or bf16")
    return value


def autocast(mode):
    if mode == "bf16":
        import torch
        return torch.autocast("mps", torch.bfloat16)
    return nullcontext()


def check_precision(mode, model):
    if precision_mode(mode) == "fp32":
        return
    import torch

    if any(p.is_floating_point() and p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("BF16 mixed precision requires FP32 model parameters")
    if (not torch.backends.mps.is_available()
            or not torch.backends.mps.is_macos_or_newer(14, 0)
            or not torch.amp.autocast_mode.is_autocast_available("mps")):
        raise RuntimeError("BF16 mixed precision requires MPS autocast on macOS 14 or newer")
    with torch.no_grad(), autocast(mode):
        probe = torch.ones((2, 2), device="mps", dtype=torch.float32)
        result = torch.mm(probe, probe)
    torch.mps.synchronize()
    if result.dtype != torch.bfloat16:
        raise RuntimeError("MPS autocast did not produce BF16 output on this Mac")
