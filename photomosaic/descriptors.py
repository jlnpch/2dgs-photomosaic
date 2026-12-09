"""Descripteurs locaux de la cible et appariement au catalogue."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .color import lab_grid

if TYPE_CHECKING:  # pragma: no cover
    from .camera import Camera
    from .model import TexturedSplatModel


def target_patch_descriptors(
    target: torch.Tensor,
    camera: "Camera",
    centers_px: torch.Tensor,
    radii_px: torch.Tensor,
    grid: int = 4,
    patch_scale: float = 1.0,
    patch_res: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Décrit le patch cible sous chaque splat.

    Args:
        target: (3,H,W) image cible dans [0,1].
        camera: caméra de la vue cible.
        centers_px: (N,2) projection des centres.
        radii_px: (N,) rayon approximatif de la vignette en pixels.
        grid: résolution du descripteur CIELAB (4x4 par défaut).
        patch_scale: marge relative autour du rayon.

    Returns:
        lab: (N, grid*grid*3), rgb_mean: (N,3), patches: (N,3,grid,grid).
    """
    n = centers_px.shape[0]
    h, w = target.shape[-2:]
    if n == 0:
        return (
            target.new_zeros((0, grid * grid * 3)),
            target.new_zeros((0, 3)),
            target.new_zeros((0, 3, grid, grid)),
        )

    # Coordonnées normalisées [-1, 1], align_corners=True.
    cx = 2.0 * centers_px[:, 0] / max(w - 1, 1) - 1.0
    cy = 2.0 * centers_px[:, 1] / max(h - 1, 1) - 1.0
    rx = (2.0 * radii_px * patch_scale / max(w - 1, 1)).clamp_min(1.0 / max(w, 1))
    ry = (2.0 * radii_px * patch_scale / max(h - 1, 1)).clamp_min(1.0 / max(h, 1))

    res = max(grid, patch_res)
    lin = torch.linspace(-1.0, 1.0, res, device=target.device, dtype=target.dtype)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    base = torch.stack((xx, yy), dim=-1)  # (grid,grid,2)

    grid_xy = torch.stack((cx[:, None, None] + base[None, :, :, 0] * rx[:, None, None],
                           cy[:, None, None] + base[None, :, :, 1] * ry[:, None, None]), dim=-1)
    patches = F.grid_sample(
        target.unsqueeze(0).expand(n, -1, -1, -1),
        grid_xy,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # (N,3,res,res)
    lab = lab_grid(patches, grid=grid)
    rgb_mean = patches.mean(dim=(-1, -2))
    return lab, rgb_mean, patches


def splat_projection_and_radius(
    model: "TexturedSplatModel",
    camera: "Camera",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projette les centres et estime le rayon écran de chaque splat."""
    with torch.no_grad():
        mu = model.mu.detach()
        scales = model.scales.detach()
        centers, depth = camera.project(mu)
        radius_world = scales.max(dim=-1).values
        safe_depth = depth.clamp_min(1e-5)
        radius_px = radius_world * camera.fx / safe_depth
        valid = depth > 1e-4
    return centers, radius_px, valid


def match_cost(
    target_lab: torch.Tensor,
    catalog_lab: torch.Tensor,
    target_dino: torch.Tensor | None = None,
    catalog_dino: torch.Tensor | None = None,
    dino_weight: float = 0.25,
) -> torch.Tensor:
    """Matrice de coût (N,M), plus petite = meilleure correspondance."""
    cost = torch.cdist(target_lab, catalog_lab, p=2)
    if target_dino is not None and catalog_dino is not None and dino_weight > 0:
        d_dino = torch.cdist(
            F.normalize(target_dino, dim=-1),
            F.normalize(catalog_dino, dim=-1),
            p=2,
        )
        # Les deux distances sont d'ordres différents : on normalise la
        # distance DINO par sa médiane avant de la mélanger.
        cost = cost + dino_weight * d_dino / d_dino.median().clamp_min(1e-6)
    return cost
