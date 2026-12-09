"""Primitives géométriques et conversions de rotation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Quaternion (w, x, y, z) -> matrices de rotation dont les colonnes
    sont les axes locaux (u, v, normale)."""
    q = F.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), -1)
    row1 = torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), -1)
    row2 = torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), -1)
    return torch.stack((row0, row1, row2), -2)


def matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Matrices de rotation -> quaternions (w, x, y, z).

    Boucle volontairement simple : appelée uniquement à l'initialisation.
    """
    if m.ndim == 2:
        m = m.unsqueeze(0)
    out = []
    for mat in m.detach().cpu():
        trace = float(mat[0, 0] + mat[1, 1] + mat[2, 2])
        if trace > 0.0:
            s = math.sqrt(trace + 1.0) * 2.0
            w = 0.25 * s
            x = (float(mat[2, 1]) - float(mat[1, 2])) / s
            y = (float(mat[0, 2]) - float(mat[2, 0])) / s
            z = (float(mat[1, 0]) - float(mat[0, 1])) / s
        elif float(mat[0, 0]) > float(mat[1, 1]) and float(mat[0, 0]) > float(mat[2, 2]):
            s = math.sqrt(1.0 + float(mat[0, 0]) - float(mat[1, 1]) - float(mat[2, 2])) * 2.0
            w = (float(mat[2, 1]) - float(mat[1, 2])) / s
            x = 0.25 * s
            y = (float(mat[0, 1]) + float(mat[1, 0])) / s
            z = (float(mat[0, 2]) + float(mat[2, 0])) / s
        elif float(mat[1, 1]) > float(mat[2, 2]):
            s = math.sqrt(1.0 + float(mat[1, 1]) - float(mat[0, 0]) - float(mat[2, 2])) * 2.0
            w = (float(mat[0, 2]) - float(mat[2, 0])) / s
            x = (float(mat[0, 1]) + float(mat[1, 0])) / s
            y = 0.25 * s
            z = (float(mat[1, 2]) + float(mat[2, 1])) / s
        else:
            s = math.sqrt(1.0 + float(mat[2, 2]) - float(mat[0, 0]) - float(mat[1, 1])) * 2.0
            w = (float(mat[1, 0]) - float(mat[0, 1])) / s
            x = (float(mat[0, 2]) + float(mat[2, 0])) / s
            y = (float(mat[1, 2]) + float(mat[2, 1])) / s
            z = 0.25 * s
        q = torch.tensor([w, x, y, z], dtype=mat.dtype)
        out.append(F.normalize(q, dim=0))
    return torch.stack(out).to(device=m.device, dtype=m.dtype)


def look_at_rotation(eye: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Construit une rotation monde -> caméra (convention OpenCV).

    Les lignes de R sont : droite, bas, avant. L'axe +Z caméra regarde
    donc de la caméra vers la cible.
    """
    forward = F.normalize(target - eye, dim=-1)
    right = torch.cross(forward, up, dim=-1)
    if right.norm() < 1e-8:
        up = torch.tensor([1.0, 0.0, 0.0], dtype=eye.dtype, device=eye.device)
        right = torch.cross(forward, up, dim=-1)
    right = F.normalize(right, dim=-1)
    down = torch.cross(forward, right, dim=-1)
    return torch.stack((right, down, forward), dim=0)
