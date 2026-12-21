"""Fit one metric scale per sample from the input views, without target images or sensor depth."""

from __future__ import annotations

import torch


def _scale_terms(depth, intrinsics, points, mask):
    """Accumulate the numerator and denominator over corresponding camera-space pixels."""
    n, height, width = depth.shape
    if (
        intrinsics.shape != (n, 3, 3)
        or points.shape != (n, height, width, 3)
        or mask.shape != depth.shape
    ):
        raise ValueError(
            "VGGT depth, intrinsics and MoGe points must use the same views and pixel grid"
        )
    focal_lengths = intrinsics.diagonal(dim1=-2, dim2=-1)[:, :2]
    if not torch.isfinite(intrinsics).all() or (focal_lengths <= 0).any():
        raise ValueError("Invalid predicted intrinsics")
    y, x = torch.meshgrid(
        torch.arange(height, device=depth.device),
        torch.arange(width, device=depth.device),
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).double().view(-1, 3)
    inverse, info = torch.linalg.inv_ex(intrinsics.double())
    if info.any():
        raise ValueError("Singular predicted intrinsics")
    rays = pixels @ inverse.transpose(-1, -2)
    vggt = rays.reshape(n, height, width, 3) * depth[..., None].double()
    valid = mask.bool() & (depth > 0) & (points[..., 2] > 0)
    valid &= torch.isfinite(vggt).all(-1) & torch.isfinite(points).all(-1)
    vggt = vggt[valid]
    metric = points[valid].double()
    return (vggt * metric).sum(), vggt.square().sum()


@torch.inference_mode()
def estimate_scale(model, rgb, depth, intrinsics, *, batch_size=1, resolution_level=9):
    """Return meters per VGGT unit for one sample.

    rgb is the same float RGB tensor [V, 3, H, W] in [0, 1] used by VGGT.
    Pass its predicted depth [V, H, W] or [V, H, W, 1] and pixel intrinsics
    [V, 3, 3]. Use a frozen MoGe-2 model in eval mode.
    """
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    if rgb.ndim != 4 or rgb.shape[1] != 3 or depth.shape != rgb[:, 0].shape:
        raise ValueError("RGB and VGGT depth must share one view and pixel grid")
    if batch_size < 1 or len(rgb) == 0 or intrinsics.shape != (len(rgb), 3, 3):
        raise ValueError("Expected a positive batch size and one intrinsic matrix per view")
    if not rgb.is_floating_point() or not (torch.isfinite(rgb) & (rgb >= 0) & (rgb <= 1)).all():
        raise ValueError("Expected finite RGB inputs in [0, 1]")
    # Sum dot products over pixels, so processing the same views in smaller
    # batches cannot change their relative weights.
    numerator = denominator = 0.0
    for start in range(0, len(rgb), batch_size):
        part = slice(start, start + batch_size)
        pred = model.infer(rgb[part], resolution_level=resolution_level, use_fp16=rgb.is_cuda)
        xy, xx = _scale_terms(
            depth[part].to(rgb.device),
            intrinsics[part].to(rgb.device),
            pred["points"],
            pred["mask"],
        )
        numerator += xy
        denominator += xx
    if denominator <= 0:
        raise ValueError("No valid input correspondences for scale calibration")
    scale = numerator / denominator
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError("Could not fit a finite positive scale from the valid input pixels")
    return scale.item()
