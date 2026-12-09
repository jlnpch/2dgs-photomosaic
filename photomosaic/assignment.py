"""Appariement global discret entre splats et photographies.

Deux solveurs sont fournis :
- Hongrois (scipy) : affectation un-à-un optimale, sans répétition ;
- Sinkhorn : transport entropique, utile pour de grands N et pour
  produire une affectation douce avant récupération discrète.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .camera import Camera
from .catalog import DinoEncoder, TextureCatalog
from .descriptors import (
    match_cost,
    splat_projection_and_radius,
    target_patch_descriptors,
)
from .model import TexturedSplatModel


@dataclass
class AssignmentResult:
    ids: torch.Tensor
    cost: torch.Tensor
    usage: torch.Tensor
    method: str


def sinkhorn(cost: torch.Tensor, epsilon: float = 0.05, iterations: int = 100) -> torch.Tensor:
    """Transport entropique à marges uniformes.

    Si N > M, la marge ligne est ramenée à M/N de sorte que le problème
    reste faisable (plusieurs splats peuvent alors partager une photo).
    """
    n, m = cost.shape
    if n == 0 or m == 0:
        return cost.new_zeros((n, m))
    log_r = torch.full((n,), -float(np.log(n)), device=cost.device, dtype=cost.dtype)
    log_c = torch.full((m,), -float(np.log(m)), device=cost.device, dtype=cost.dtype)
    if n > m:
        # Chaque colonne peut recevoir n/m splats : marge ligne normalisée.
        log_r = torch.full((n,), -float(np.log(m)), device=cost.device, dtype=cost.dtype)

    log_k = -cost / max(epsilon, 1e-6)
    for _ in range(iterations):
        log_k = log_k - torch.logsumexp(log_k, dim=1, keepdim=True) + log_r[:, None]
        log_k = log_k - torch.logsumexp(log_k, dim=0, keepdim=True) + log_c[None, :]
    return log_k.exp().clamp_min(0.0)


def _greedy_unique(cost: torch.Tensor, assigned: torch.Tensor | None = None) -> torch.Tensor:
    """Affectation gloutonne sans répétition (colonnes rares)."""
    n, m = cost.shape
    ids = torch.full((n,), -1, dtype=torch.long, device=cost.device)
    if assigned is not None:
        ids.copy_(assigned)
    used = torch.zeros(m, dtype=torch.bool, device=cost.device)
    if assigned is not None:
        valid = assigned >= 0
        used[assigned[valid]] = True
    flat = cost.detach().cpu().flatten().numpy()
    order = np.argsort(flat)
    for flat_idx in order:
        i, j = divmod(int(flat_idx), m)
        if ids[i] >= 0 or used[j]:
            continue
        ids[i] = j
        used[j] = True
        if bool(used.all()):
            break
    if (ids < 0).any():
        # Plus de photos libres : on répète les moins mauvaises.
        remaining = (ids < 0).nonzero(as_tuple=False).flatten()
        for i in remaining:
            ids[i] = int(cost[i].argmin().item())
    return ids


def solve_assignment(
    cost: torch.Tensor,
    method: str = "hungarian",
    sinkhorn_epsilon: float = 0.05,
    sinkhorn_iterations: int = 100,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Retourne (ids, transport_soft) pour une matrice de coût (N,M)."""
    n, m = cost.shape
    if n == 0:
        return torch.empty(0, dtype=torch.long, device=cost.device), None

    method = method.lower()
    soft = None
    if method == "sinkhorn" or method == "sinkhorn+hungarian":
        soft = sinkhorn(cost, sinkhorn_epsilon, sinkhorn_iterations)

    if method in {"hungarian", "sinkhorn+hungarian"} and n <= 5000 and m <= 5000:
        try:
            from scipy.optimize import linear_sum_assignment

            matrix = cost.detach().cpu().numpy()
            rows, cols = linear_sum_assignment(matrix)
            ids = torch.full((n,), -1, dtype=torch.long, device=cost.device)
            ids[torch.as_tensor(rows, dtype=torch.long, device=cost.device)] = torch.as_tensor(
                cols, dtype=torch.long, device=cost.device
            )
            ids = _greedy_unique(cost, ids)
            return ids, soft
        except Exception:
            pass

    # Sinkhorn seul ou secours pour les très grandes matrices : on part
    # d'une affectation gloutonne sans répétition (quand c'est possible).
    ids = _greedy_unique(cost)
    return ids, soft


def build_assignment(
    model: TexturedSplatModel,
    catalog: TextureCatalog,
    cameras: list[Camera],
    targets: list[torch.Tensor],
    method: str = "hungarian",
    sinkhorn_epsilon: float = 0.05,
    sinkhorn_iterations: int = 100,
    dino_encoder: DinoEncoder | None = None,
    dino_weight: float = 0.25,
) -> AssignmentResult:
    """Décrit le patch cible sous chaque splat, puis l'apparie au catalogue."""
    if len(cameras) != len(targets):
        raise ValueError("Une cible doit correspondre à chaque caméra.")

    labs, patches_primary = [], None
    for idx, (camera, target) in enumerate(zip(cameras, targets)):
        centers, radii, valid = splat_projection_and_radius(model, camera)
        lab, _, patches = target_patch_descriptors(
            target.to(model.mu.device),
            camera,
            centers,
            radii,
            grid=4,
            patch_scale=1.15,
        )
        # Un splat hors champ reçoit le descripteur moyen de la cible.
        if not bool(valid.all()):
            mean_lab = lab.mean(dim=0, keepdim=True)
            lab = torch.where(valid[:, None], lab, mean_lab)
        labs.append(lab)
        if idx == 0:
            patches_primary = patches

    target_lab = torch.stack(labs, dim=0).mean(dim=0)
    cost = match_cost(target_lab, catalog.lab)

    if dino_encoder is not None and catalog.dino is not None and patches_primary is not None:
        # Les patchs 4x4 sont agrandis pour l'encodeur DINOv2.
        big = F.interpolate(patches_primary, size=(224, 224), mode="bilinear", align_corners=False)
        target_dino = dino_encoder.encode(big)
        cost = match_cost(
            target_lab,
            catalog.lab,
            target_dino=target_dino,
            catalog_dino=catalog.dino,
            dino_weight=dino_weight,
        )

    ids, _ = solve_assignment(cost, method, sinkhorn_epsilon, sinkhorn_iterations)
    usage = torch.bincount(ids, minlength=catalog.size)
    return AssignmentResult(ids=ids, cost=cost, usage=usage, method=method)
