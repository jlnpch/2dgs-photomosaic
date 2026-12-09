"""Catalogue de vraies photographies et descripteurs pré-calculés."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .color import lab_grid


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class DinoEncoder:
    """Encodeur DINOv2 optionnel.

    Le premier appel télécharge le modèle via torch.hub. En cas d'absence de
    réseau, l'appelant doit gérer ``None`` et continuer avec CIELAB seul.
    """

    def __init__(self, device: torch.device, model_name: str = "dinov2_vits14"):
        self.device = device
        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            trust_repo=True,
            verbose=False,
        )
        self.model.eval().to(device)
        self.dim = int(getattr(self.model, "embed_dim", 384))

    @torch.no_grad()
    def encode(self, images: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        # images: (N,3,H,W) dans [0,1], redimensionnées en 224x224.
        outputs = []
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        for start in range(0, images.shape[0], batch_size):
            batch = images[start : start + batch_size]
            batch = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
            batch = (batch - mean) / std
            feat = self.model(batch.to(self.device))
            outputs.append(F.normalize(feat.float(), dim=-1).cpu())
        return torch.cat(outputs, dim=0)


@dataclass
class TextureCatalog:
    textures: torch.Tensor  # (M,3,S,S)
    aspects: torch.Tensor  # (M,) largeur/hauteur natives
    lab: torch.Tensor  # (M,48)
    names: list[str] = field(default_factory=list)
    dino: torch.Tensor | None = None  # (M,D)
    source_dir: str | None = None

    @property
    def size(self) -> int:
        return int(self.textures.shape[0])

    def to(self, device) -> "TextureCatalog":
        self.textures = self.textures.to(device)
        self.aspects = self.aspects.to(device)
        self.lab = self.lab.to(device)
        if self.dino is not None:
            self.dino = self.dino.to(device)
        return self

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "textures": self.textures.cpu(),
                "aspects": self.aspects.cpu(),
                "lab": self.lab.cpu(),
                "names": self.names,
                "dino": None if self.dino is None else self.dino.cpu(),
                "source_dir": self.source_dir,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "TextureCatalog":
        data = torch.load(path, map_location=device, weights_only=False)
        return cls(
            textures=data["textures"].to(device),
            aspects=data["aspects"].to(device),
            lab=data["lab"].to(device),
            names=list(data.get("names", [])),
            dino=None if data.get("dino") is None else data["dino"].to(device),
            source_dir=data.get("source_dir"),
        )


def find_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Catalogue introuvable: {directory}")
    paths = [p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(paths)


def load_image_float(path: str | Path, size: tuple[int, int] | int) -> tuple[torch.Tensor, float]:
    """Charge une image RGB redimensionnée en (3,H,W), aspect natif séparé."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        native_w, native_h = im.size
        if isinstance(size, int):
            target_size = (size, size)
        else:
            target_size = (int(size[1]), int(size[0]))
        im = im.resize((target_size[1], target_size[0]), Image.Resampling.LANCZOS)
        array = np.asarray(im).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    return tensor, native_w / max(native_h, 1)


def load_catalogue(
    directory: str | Path,
    texture_size: int = 256,
    limit: int = 0,
    device="cpu",
    use_dino: bool = False,
    cache_path: str | Path | None = None,
) -> TextureCatalog:
    """Charge et encode toutes les photos d'un dossier.

    ``aspects`` conserve le ratio natif (largeur/hauteur), même si la texture
    est stockée en carré pour un échantillonnage GPU homogène.
    """
    directory = Path(directory)
    paths = find_images(directory)
    if not paths:
        raise FileNotFoundError(f"Aucune image dans {directory}")
    if limit and limit > 0:
        # Échantillonnage régulier pour ne pas prendre uniquement les
        # premières images (souvent triées par nom).
        stride = max(1, len(paths) // limit)
        paths = paths[::stride][:limit]

    textures, aspects = [], []
    for path in paths:
        tex, aspect = load_image_float(path, texture_size)
        textures.append(tex)
        aspects.append(aspect)
    textures_t = torch.stack(textures, 0)
    aspects_t = torch.tensor(aspects, dtype=torch.float32)
    lab = lab_grid(textures_t, grid=4)

    dino = None
    if use_dino:
        try:
            encoder = DinoEncoder(torch.device(device))
            dino = encoder.encode(textures_t)
        except Exception as exc:  # pragma: no cover - dépend du réseau
            warnings.warn(
                f"DINOv2 indisponible ({exc}); poursuite avec CIELAB seul.",
                RuntimeWarning,
                stacklevel=2,
            )

    catalog = TextureCatalog(
        textures=textures_t.to(device),
        aspects=aspects_t.to(device),
        lab=lab.to(device),
        names=[p.name for p in paths],
        dino=None if dino is None else dino.to(device),
        source_dir=str(directory),
    )
    if cache_path is not None:
        catalog.save(cache_path)
    return catalog


def catalog_manifest(catalog: TextureCatalog, path: str | Path) -> None:
    data = [
        {"index": i, "name": name, "aspect": float(catalog.aspects[i])}
        for i, name in enumerate(catalog.names)
    ]
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
