"""Opt-in FP32 volume resize using two differentiable bilinear passes."""
import torch
from torch.nn import functional as F

__all__ = ("trilinear_2x",)


def trilinear_2x(x):
    """Double D, H and W of an NCDHW tensor with align_corners=False.

    For backends lacking native trilinear interpolation. Both passes stay on
    the input device. The intermediate spatial planes require extra storage.
    """
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.layout != torch.strided:
        raise TypeError("Expected a strided FP32 tensor")
    if x.ndim != 5 or any(size == 0 for size in x.shape):
        raise ValueError("Expected a nonempty five-dimensional NCDHW tensor")

    n, c, d, h, w = x.shape
    # Treat each depth plane as an independent image.
    planes = x.movedim(2, 1).flatten(0, 1)
    planes = F.interpolate(planes, size=(2 * h, 2 * w), mode="bilinear", align_corners=False)
    # Keep the spatial index fixed while interpolating along depth.
    volume = planes.reshape(n, d, c, 2 * h, 2 * w).movedim(1, 2)
    columns = volume.flatten(3)
    doubled = F.interpolate(columns, size=(2 * d, columns.size(3)), mode="bilinear", align_corners=False)
    return doubled.reshape(n, c, 2 * d, 2 * h, 2 * w)
