"""Fonctions de coût et verrous anti-triche."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .camera import Camera
from .config import LossConfig
from .model import TexturedSplatModel
from .renderer import RenderOutput


def _gaussian_kernel(window: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window, dtype=torch.float32) - (window - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)


def ssim(img1: torch.Tensor, img2: torch.Tensor, window: int = 7) -> torch.Tensor:
    """SSIM moyen sur les canaux, images (H,W,3) ou (1,3,H,W)."""
    if img1.ndim == 3:
        img1 = img1.permute(2, 0, 1).unsqueeze(0)
    if img2.ndim == 3:
        img2 = img2.permute(2, 0, 1).unsqueeze(0)
    channels = img1.shape[1]
    window = min(window, img1.shape[-1] if img1.shape[-1] % 2 == 1 else img1.shape[-1] - 1)
    window = max(3, window)
    kernel = _gaussian_kernel(window).to(device=img1.device, dtype=img1.dtype)
    kernel = kernel.repeat(channels, 1, 1, 1)
    pad = window // 2
    mode = "reflect" if min(img1.shape[-2:]) > pad else "replicate"
    x = F.pad(img1, (pad, pad, pad, pad), mode=mode)
    y = F.pad(img2, (pad, pad, pad, pad), mode=mode)
    mu_x = F.conv2d(x, kernel, groups=channels)
    mu_y = F.conv2d(y, kernel, groups=channels)
    sigma_x = F.conv2d(x * x, kernel, groups=channels) - mu_x * mu_x
    sigma_y = F.conv2d(y * y, kernel, groups=channels) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, kernel, groups=channels) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    )
    return score.mean()


def to_hwc(image: torch.Tensor) -> torch.Tensor:
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        return image.permute(1, 2, 0)
    return image


def photo_loss(render_out: RenderOutput, target: torch.Tensor, cfg: LossConfig) -> torch.Tensor:
    target = to_hwc(target)
    l1 = (render_out.color - target).abs().mean()
    structural = 1.0 - ssim(render_out.color, target)
    return cfg.l1 * l1 + cfg.ssim * structural


def ratio_loss(model: TexturedSplatModel) -> torch.Tensor:
    scales = model.scales
    native = model.aspect_targets.clamp_min(1e-3)
    log_error = torch.log(scales[:, 0] / scales[:, 1].clamp_min(1e-8)) - torch.log(native)
    return (log_error**2).mean()


def angle_loss(
    model: TexturedSplatModel,
    cameras: Sequence[Camera],
    cos_min: float = 0.5,
) -> torch.Tensor:
    """Chaque splat doit être lisible depuis au moins une caméra cible."""
    normal = model.basis()[..., 2]
    penalties = []
    for camera in cameras:
        view = F.normalize(camera.center.to(model.mu.device) - model.mu, dim=-1)
        cosine = (normal * view).sum(-1).abs().clamp(0.0, 1.0)
        penalties.append(F.relu(cos_min - cosine).pow(2))
    return torch.stack(penalties, dim=0).min(dim=0).values.mean()


def over_loss(render_out: RenderOutput, model: TexturedSplatModel, cfg: LossConfig) -> torch.Tensor:
    entropy = (model.opacity * (1.0 - model.opacity)).mean()
    excess = F.relu(render_out.weight_sum - cfg.over_weight_limit).pow(2).mean()
    return entropy + excess


def depth_loss(model: TexturedSplatModel, min_std: float) -> torch.Tensor:
    z = model.mu[:, 2]
    std = z.std(unbiased=False)
    return F.relu(min_std - std).pow(2)


def coverage_loss(render_out: RenderOutput) -> torch.Tensor:
    return (1.0 - render_out.alpha).mean()


def compute_losses(
    model: TexturedSplatModel,
    render_out: RenderOutput,
    target: torch.Tensor,
    cameras: Sequence[Camera],
    cfg: LossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    terms = {
        "photo": photo_loss(render_out, target, cfg),
        "ratio": ratio_loss(model),
        "angle": angle_loss(model, cameras, cfg.min_frontal_cos),
        "over": over_loss(render_out, model, cfg),
        "depth": depth_loss(model, model.cfg.min_depth_std),
        "coverage": coverage_loss(render_out),
    }
    total = (
        cfg.photo * terms["photo"]
        + cfg.ratio * terms["ratio"]
        + cfg.angle * terms["angle"]
        + cfg.over * terms["over"]
        + cfg.depth * terms["depth"]
        + cfg.coverage * terms["coverage"]
    )
    return total, {k: float(v.detach().cpu()) for k, v in terms.items()}
