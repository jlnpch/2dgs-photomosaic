"""Rastériseur différentiable exact par intersection rayon-plan.

Pour chaque pixel, on intersecte le rayon caméra avec le plan de chaque
surfel, on convertit l'intersection en coordonnées locales (u,v), on
échantillonne la texture bilinéairement, puis on effectue l'alpha-blending
front-to-back dans l'ordre des profondeurs.

Pour un prototype N <= ~1500, cette implémentation PyTorch pure suffit.
Une version CUDA (gsplat/2DGS) pourra réutiliser exactement les mêmes
sorties et la même fonction de coût.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .camera import Camera
from .catalog import TextureCatalog
from .model import TexturedSplatModel


@dataclass
class RenderOutput:
    color: torch.Tensor  # (H,W,3), composite sur le fond
    alpha: torch.Tensor  # (H,W,1), couverture
    depth: torch.Tensor  # (H,W), profondeur moyenne des intersections
    weight_sum: torch.Tensor  # (H,W), somme des poids alpha avant blending
    raw_color: torch.Tensor | None = None  # (H,W,3), sans composite de fond


def render(
    model: TexturedSplatModel,
    camera: Camera,
    catalog: TextureCatalog | None = None,
    mode: str = "texture",
    background: float | torch.Tensor = 0.0,
    chunk_size: int = 1024,
    near: float = 1e-4,
) -> RenderOutput:
    """Rend la scène depuis une caméra.

    Args:
        mode: "texture" (photos assignées) ou "color" (couleur unie,
            phase d'amorçage).
    """
    if mode not in {"texture", "color"}:
        raise ValueError("mode doit être 'texture' ou 'color'")
    if mode == "texture" and catalog is None:
        raise ValueError("catalog requis en mode texture")

    device = model.mu.device
    dtype = model.mu.dtype
    h, w = camera.height, camera.width

    axes = model.basis()
    u_axis, v_axis, normal = axes[..., 0], axes[..., 1], axes[..., 2]
    mu = model.mu
    scales = model.scales
    sx = scales[:, 0:1]
    sy = scales[:, 1:2]
    opacity = model.opacity
    power = model.cfg.mask_power

    if mode == "texture":
        textures = catalog.textures[model.texture_ids.clamp(0, catalog.size - 1)]
        if catalog.textures.shape[-1] != catalog.textures.shape[-2]:
            raise ValueError("Les textures du catalogue doivent être carrées.")
    else:
        textures = None
        solid = model.colors

    if isinstance(background, (int, float)):
        bg = torch.full((3,), float(background), device=device, dtype=dtype)
    else:
        bg = background.to(device=device, dtype=dtype)

    pixels_all = camera.pixel_coords()
    colors_out, raw_out, alpha_out, depth_out, weight_out = [], [], [], [], []

    for start in range(0, pixels_all.shape[0], chunk_size):
        pixels = pixels_all[start : start + chunk_size]
        b = pixels.shape[0]
        origins, dirs = camera.rays(pixels)  # (B,3)

        denom = dirs @ normal.transpose(0, 1)  # (B,N)
        rel_mu = mu.unsqueeze(0) - origins.unsqueeze(1)  # (B,N,3)
        num = (rel_mu * normal.unsqueeze(0)).sum(-1)  # (B,N)
        denom_safe = torch.where(
            denom.abs() < 1e-8, torch.full_like(denom, 1e-8), denom
        )
        t = num / denom_safe
        # Un plan presque parallèle au rayon produit un t énorme, puis des
        # u/v énormes. Sans garde-fou, le backward de |u|^p * exp(-|u|^p)
        # peut donner 0 * inf = NaN, même si le forward vaut 0.
        valid = (t > near) & (denom.abs() > 1e-4) & torch.isfinite(t)

        points = origins.unsqueeze(1) + t.unsqueeze(-1) * dirs.unsqueeze(1)
        rel = points - mu.unsqueeze(0)
        u = (rel * u_axis.unsqueeze(0)).sum(-1) / sx.squeeze(-1).unsqueeze(0)
        v = (rel * v_axis.unsqueeze(0)).sum(-1) / sy.squeeze(-1).unsqueeze(0)

        inside = (u.abs() <= 1.0) & (v.abs() <= 1.0) & valid
        zeros = torch.zeros_like(u)
        u_eval = torch.where(inside, u.clamp(-2.0, 2.0), zeros)
        v_eval = torch.where(inside, v.clamp(-2.0, 2.0), zeros)
        mask = torch.exp(
            -(u_eval.abs().pow(power) + v_eval.abs().pow(power))
        ) * inside
        alpha = opacity.unsqueeze(0) * mask  # (B,N)

        if mode == "texture":
            # grid_sample: (N,C,S,S) x (N,1,B,2) -> (N,C,1,B)
            u_tex = torch.where(inside, u.clamp(-1.0, 1.0), zeros)
            v_tex = torch.where(inside, v.clamp(-1.0, 1.0), zeros)
            grid = torch.stack((u_tex, v_tex), dim=-1).transpose(0, 1).unsqueeze(1)
            sampled = F.grid_sample(
                textures,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            splat_colors = sampled.squeeze(2).permute(2, 0, 1)  # (B,N,3)
        else:
            splat_colors = solid.unsqueeze(0).expand(b, -1, -1)

        depth_key = torch.where(valid, t, torch.full_like(t, float("inf")))
        order = depth_key.argsort(dim=1)  # near -> far
        alpha_sorted = torch.gather(alpha, 1, order)
        # 0 * inf = NaN : on remplace les profondeurs invalides par 0 avant
        # la pondération (leur alpha est déjà nul).
        t_safe = torch.where(valid, t, torch.zeros_like(t))
        t_sorted = torch.gather(t_safe, 1, order)
        color_sorted = torch.gather(
            splat_colors, 1, order.unsqueeze(-1).expand(-1, -1, 3)
        )

        cum = torch.cumprod((1.0 - alpha_sorted).clamp(0.0, 1.0), dim=1)
        ones = torch.ones((b, 1), device=device, dtype=dtype)
        trans_before = torch.cat((ones, cum[:, :-1]), dim=1)
        weights = alpha_sorted * trans_before

        color = (weights.unsqueeze(-1) * color_sorted).sum(dim=1)
        trans_final = cum[:, -1]
        alpha_pix = 1.0 - trans_final
        depth = (weights * t_sorted).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-8)
        depth = torch.where(alpha_pix > 1e-6, depth, torch.zeros_like(depth))
        wsum = alpha_sorted.sum(dim=1)

        composite = color + trans_final.unsqueeze(-1) * bg
        colors_out.append(composite)
        raw_out.append(color)
        alpha_out.append(alpha_pix.unsqueeze(-1))
        depth_out.append(depth)
        weight_out.append(wsum)

    color_full = torch.cat(colors_out, 0).reshape(h, w, 3)
    raw_full = torch.cat(raw_out, 0).reshape(h, w, 3)
    alpha_full = torch.cat(alpha_out, 0).reshape(h, w, 1)
    depth_full = torch.cat(depth_out, 0).reshape(h, w)
    weight_full = torch.cat(weight_out, 0).reshape(h, w)
    return RenderOutput(
        color=color_full,
        alpha=alpha_full,
        depth=depth_full,
        weight_sum=weight_full,
        raw_color=raw_full,
    )
