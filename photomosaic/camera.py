"""Caméra sténopé et génération de rayons.

Convention OpenCV : x à droite, y vers le bas, z vers l'avant.
``R, t`` transforment un point monde en coordonnées caméra :
``p_cam = R @ p_world + t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .geometry import look_at_rotation


@dataclass
class Camera:
    width: int
    height: int
    fov_deg: float
    R: torch.Tensor  # (3, 3)
    t: torch.Tensor  # (3,)
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_look_at(
        cls,
        eye,
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        width: int = 256,
        height: int = 256,
        fov_deg: float = 45.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "Camera":
        eye_t = torch.as_tensor(eye, dtype=dtype, device=device)
        target_t = torch.as_tensor(target, dtype=dtype, device=device)
        up_t = torch.as_tensor(up, dtype=dtype, device=device)
        R = look_at_rotation(eye_t, target_t, up_t)
        t = -R @ eye_t
        focal = (width * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
        return cls(
            width=width,
            height=height,
            fov_deg=fov_deg,
            R=R,
            t=t,
            fx=focal,
            fy=focal,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
        )

    @property
    def device(self) -> torch.device:
        return self.R.device

    @property
    def dtype(self) -> torch.dtype:
        return self.R.dtype

    @property
    def center(self) -> torch.Tensor:
        return -self.R.transpose(0, 1) @ self.t

    def pixel_coords(self) -> torch.Tensor:
        """Coordonnées pixel (H*W, 2), ordre ligne par ligne."""
        yy, xx = torch.meshgrid(
            torch.arange(self.height, dtype=self.dtype, device=self.device),
            torch.arange(self.width, dtype=self.dtype, device=self.device),
            indexing="ij",
        )
        return torch.stack((xx, yy), dim=-1).reshape(-1, 2)

    def rays(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne origines (B,3) et directions monde normalisées (B,3)."""
        x = (pixels[:, 0] - self.cx) / self.fx
        y = (pixels[:, 1] - self.cy) / self.fy
        d_cam = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        d_cam = F.normalize(d_cam, dim=-1)
        d_world = d_cam @ self.R  # R^T @ d_cam
        origins = self.center.expand_as(d_world)
        return origins, d_world

    def project(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Projette (N,3) points monde -> pixels (N,2) et profondeur (N,)."""
        pts_cam = points @ self.R.transpose(0, 1) + self.t
        z = pts_cam[..., 2]
        safe_z = torch.where(z.abs() < 1e-6, torch.ones_like(z) * 1e-6, z)
        u = self.fx * pts_cam[..., 0] / safe_z + self.cx
        v = self.fy * pts_cam[..., 1] / safe_z + self.cy
        return torch.stack((u, v), dim=-1), z

    def unproject(self, pixels: torch.Tensor, depths: torch.Tensor) -> torch.Tensor:
        """Pixels (N,2) et profondeur caméra (N,) -> points monde (N,3)."""
        x = (pixels[:, 0] - self.cx) / self.fx * depths
        y = (pixels[:, 1] - self.cy) / self.fy * depths
        p_cam = torch.stack((x, y, depths), dim=-1)
        return (p_cam - self.t) @ self.R

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fov_deg": self.fov_deg,
            "R": self.R.detach().cpu(),
            "t": self.t.detach().cpu(),
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }

    @classmethod
    def from_dict(cls, d: dict, device="cpu", dtype=torch.float32) -> "Camera":
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            fov_deg=float(d["fov_deg"]),
            R=torch.as_tensor(d["R"], dtype=dtype, device=device),
            t=torch.as_tensor(d["t"], dtype=dtype, device=device),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
        )


def primary_camera(
    height: int,
    width: int,
    fov_deg: float = 45.0,
    distance: float = 4.0,
    altitude: float = 0.0,
    device="cpu",
    dtype=torch.float32,
) -> Camera:
    return Camera.from_look_at(
        eye=(0.0, altitude, distance),
        target=(0.0, altitude, 0.0),
        up=(0.0, 1.0, 0.0),
        width=width,
        height=height,
        fov_deg=fov_deg,
        device=device,
        dtype=dtype,
    )


def orbit_camera(
    angle_deg: float,
    height: int,
    width: int,
    fov_deg: float = 45.0,
    radius: float = 4.0,
    elevation_deg: float = 0.0,
    device="cpu",
    dtype=torch.float32,
) -> Camera:
    a = math.radians(angle_deg)
    e = math.radians(elevation_deg)
    eye = (
        radius * math.cos(e) * math.sin(a),
        radius * math.sin(e),
        radius * math.cos(e) * math.cos(a),
    )
    return Camera.from_look_at(
        eye=eye,
        target=(0.0, 0.0, 0.0),
        up=(0.0, 1.0, 0.0),
        width=width,
        height=height,
        fov_deg=fov_deg,
        device=device,
        dtype=dtype,
    )
