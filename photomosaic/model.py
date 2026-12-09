"""Primitive 2DGS texturée : surfel planaire orientable."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera import Camera
from .geometry import matrix_to_quat, quat_to_matrix
from .config import ModelConfig


def _sample_rgb(image: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """Échantillonne (3,H,W) à des coordonnées pixel (N,2)."""
    h, w = image.shape[-2:]
    gx = 2.0 * pixels[:, 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * pixels[:, 1] / max(h - 1, 1) - 1.0
    grid = torch.stack((gx, gy), dim=-1).view(1, -1, 1, 2)
    out = F.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return out[0, :, :, 0].transpose(0, 1)


class TexturedSplatModel(nn.Module):
    """N splats planaires, chacun porteur d'une photo du catalogue.

    Paramètres optimisés :
        mu           (N,3)  centre monde
        quat         (N,4)  orientation (w,x,y,z)
        log_scales   (N,2)  log des demi-axes locaux
        opacity_logit(N,)   opacité globale
        colors       (N,3)  couleur unie pour la phase d'amorçage

    Buffers discrets (non différentiables) :
        texture_ids  (N,)   index de la photo affectée
        aspect_targets (N,) ratio natif de la photo affectée
    """

    def __init__(
        self,
        num_splats: int,
        cfg: ModelConfig,
        device="cpu",
        dtype=torch.float32,
    ):
        super().__init__()
        self.num_splats = int(num_splats)
        self.cfg = cfg
        self.mu = nn.Parameter(torch.zeros(num_splats, 3, device=device, dtype=dtype))
        self.quat = nn.Parameter(
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype).repeat(num_splats, 1)
        )
        self.log_scales = nn.Parameter(
            torch.full((num_splats, 2), math.log(0.05), device=device, dtype=dtype)
        )
        alpha = min(max(cfg.init_opacity, 1e-4), 1 - 1e-4)
        opacity_logit = math.log(alpha / (1 - alpha))
        self.opacity_logit = nn.Parameter(
            torch.full((num_splats,), opacity_logit, device=device, dtype=dtype)
        )
        self.color_logits = nn.Parameter(torch.zeros(num_splats, 3, device=device, dtype=dtype))
        self.register_buffer(
            "texture_ids", torch.arange(num_splats, device=device, dtype=torch.long)
        )
        self.register_buffer(
            "aspect_targets", torch.ones(num_splats, device=device, dtype=dtype)
        )

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scales.clamp(
            math.log(self.cfg.min_scale), math.log(self.cfg.max_scale)
        ).exp()

    @property
    def opacity(self) -> torch.Tensor:
        return self.opacity_logit.sigmoid().clamp(
            self.cfg.min_opacity, self.cfg.max_opacity
        )

    @property
    def colors(self) -> torch.Tensor:
        return self.color_logits.sigmoid()

    def basis(self) -> torch.Tensor:
        """Matrices (N,3,3) ; colonnes = axes locaux u, v, normale."""
        return quat_to_matrix(self.quat)

    def local_axes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        R = self.basis()
        return R[..., 0], R[..., 1], R[..., 2]

    @torch.no_grad()
    def set_assignment(self, ids: torch.Tensor, aspects: torch.Tensor) -> None:
        ids = ids.to(device=self.texture_ids.device, dtype=torch.long)
        self.texture_ids.copy_(ids)
        self.aspect_targets.copy_(aspects.to(self.aspect_targets))

    @torch.no_grad()
    def initialize_from_camera(
        self,
        camera: Camera,
        target: torch.Tensor,
        depth_center: float | None = None,
    ) -> None:
        """Place une grille stratifiée de splats devant la caméra cible.

        Chaque centre est placé sur le rayon du pixel qu'il doit couvrir,
        avec une profondeur aléatoire autour du plan cible. Ainsi la
        projection initiale couvre déjà l'image cible.
        """
        n = self.num_splats
        h, w = target.shape[-2:]
        if depth_center is None:
            depth_center = camera.center.norm()
        depth_center = float(depth_center)

        cols = max(1, int(math.ceil(math.sqrt(n * w / max(h, 1)))))
        rows = max(1, int(math.ceil(n / cols)))
        while rows * cols < n:
            cols += 1
        ys = torch.arange(rows, device=camera.device, dtype=camera.dtype)
        xs = torch.arange(cols, device=camera.device, dtype=camera.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        cell = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)[:n]

        # Jitter dans la cellule pour éviter une grille trop rigide.
        jitter = self.cfg.init_position_jitter
        cell = cell + 0.5 + (torch.rand_like(cell) - 0.5) * jitter
        pixels = torch.stack(
            (cell[:, 0] / cols * w, cell[:, 1] / rows * h), dim=-1
        ).to(camera.device)

        depth = depth_center + (
            torch.rand(n, device=camera.device, dtype=camera.dtype) - 0.5
        ) * (2.0 * self.cfg.init_depth_jitter)
        depth = depth.clamp_min(0.2)

        mu = camera.unproject(pixels, depth)
        pitch_world = 2.0 * depth * math.tan(math.radians(camera.fov_deg) / 2.0) / cols
        # Les tuiles sont carrées au départ ; le ratio natif sera imposé
        # après le premier appariement.
        half = 0.5 * self.cfg.init_tile_overlap * pitch_world

        # Repère planaire aligné sur la caméra : u = droite, v = bas,
        # normale = droite x bas (vers l'arrière caméra, signe sans effet).
        R_plane = camera.R.transpose(0, 1)
        q = matrix_to_quat(R_plane.unsqueeze(0)).repeat(n, 1)
        colors = _sample_rgb(target.to(camera.device), pixels)

        self.mu.data.copy_(mu)
        self.quat.data.copy_(q)
        self.log_scales.data.copy_(half[:, None].repeat(1, 2).log())
        alpha = min(max(self.cfg.init_opacity, 1e-4), 1 - 1e-4)
        self.opacity_logit.data.fill_(math.log(alpha / (1 - alpha)))
        eps = 1e-3
        self.color_logits.data.copy_(
            torch.logit(colors.clamp(eps, 1 - eps))
        )
        self.aspect_targets.fill_(1.0)

    @torch.no_grad()
    def clamp_parameters(self, xy_extent: float = 5.0, z_extent: float = 2.5) -> None:
        """Garde les paramètres dans un domaine numériquement sain."""
        self.quat.data.copy_(F.normalize(self.quat.data, dim=-1))
        self.log_scales.data.clamp_(
            math.log(self.cfg.min_scale), math.log(self.cfg.max_scale)
        )
        self.opacity_logit.data.clamp_(-10.0, 10.0)
        self.mu.data[..., 0].clamp_(-xy_extent, xy_extent)
        self.mu.data[..., 1].clamp_(-xy_extent, xy_extent)
        self.mu.data[..., 2].clamp_(-z_extent, z_extent)

    def parameter_groups(self, train_cfg) -> list[dict]:
        groups = [
            {"params": [self.mu], "lr": train_cfg.lr_mu, "name": "mu"},
            {"params": [self.quat], "lr": train_cfg.lr_quat, "name": "quat"},
            {"params": [self.log_scales], "lr": train_cfg.lr_scale, "name": "scale"},
            {"params": [self.opacity_logit], "lr": train_cfg.lr_opacity, "name": "opacity"},
            {"params": [self.color_logits], "lr": train_cfg.lr_color, "name": "color"},
        ]
        return groups
