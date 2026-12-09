"""Conversions colorimétriques différentiables (sRGB -> CIELAB)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).clamp_min(0.0).pow(2.4),
    )


def linear_to_srgb(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(
        rgb <= 0.0031308,
        rgb * 12.92,
        1.055 * rgb.clamp_min(0.0).pow(1.0 / 2.4) - 0.055,
    ).clamp(0.0, 1.0)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """RGB sRGB dans [0,1] (..., 3) -> CIELAB (..., 3).

    L est dans [0, 100], a et b environ dans [-128, 127].
    """
    orig_dtype = rgb.dtype
    rgb = rgb.float()
    lin = srgb_to_linear(rgb.clamp(0.0, 1.0))
    white = _WHITE.to(device=rgb.device, dtype=rgb.dtype)

    x = (lin * torch.tensor([0.4124564, 0.3575761, 0.1804375], device=rgb.device)).sum(-1)
    y = (lin * torch.tensor([0.2126729, 0.7151522, 0.0721750], device=rgb.device)).sum(-1)
    z = (lin * torch.tensor([0.0193339, 0.1191920, 0.9503041], device=rgb.device)).sum(-1)
    xyz = torch.stack((x, y, z), dim=-1) / white

    delta = 6.0 / 29.0
    f = torch.where(
        xyz > delta**3,
        xyz.clamp_min(0.0).pow(1.0 / 3.0),
        xyz / (3.0 * delta**2) + 4.0 / 29.0,
    )
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack((L, a, b), dim=-1).to(orig_dtype)


def normalize_lab(lab: torch.Tensor) -> torch.Tensor:
    """Met L, a, b sur une échelle comparable pour les distances L2."""
    scale = torch.tensor([100.0, 128.0, 128.0], device=lab.device, dtype=lab.dtype)
    return lab / scale


def lab_grid(images: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """(N,3,H,W) -> descripteur CIELAB (N, grid*grid*3) normalisé."""
    pooled = F.adaptive_avg_pool2d(images, (grid, grid))
    lab = rgb_to_lab(pooled.permute(0, 2, 3, 1))
    return normalize_lab(lab).reshape(images.shape[0], -1)
