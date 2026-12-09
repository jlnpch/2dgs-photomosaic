"""Configuration du prototype.

Les valeurs par défaut correspondent au prototype CPU. Pour un vrai run,
utiliser ``preset="full"`` (256 px, 400+ splats, 3000 itérations) sur GPU.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    num_splats: int = 400
    texture_size: int = 256
    # Bornes numériques des échelles (demi-axes) et de l'opacité.
    min_scale: float = 2.0e-3
    max_scale: float = 0.55
    min_opacity: float = 0.005
    max_opacity: float = 0.995
    # Masque super-gaussien exp(-(|u|^p + |v|^p)).
    mask_power: float = 6.0
    # Étalement initial de la profondeur autour du plan cible.
    init_depth_jitter: float = 0.12
    # Chevauchement initial des tuiles (1.0 = jointives).
    init_tile_overlap: float = 1.55
    init_opacity: float = 0.93
    # Bruit initial sur les centres, en fraction du pas de grille.
    init_position_jitter: float = 0.32
    # Paramètres de la perte de profondeur.
    min_depth_std: float = 0.08
    # Normalisation des gradients (évite les explosions en début d'appariement).
    gradient_clip: float = 1.0


@dataclass
class LossConfig:
    # L_photo = 0.8 L1 + 0.2 (1 - SSIM)
    photo: float = 1.0
    l1: float = 0.8
    ssim: float = 0.2
    # Régularisations anti-triche.
    ratio: float = 0.08
    angle: float = 0.35
    over: float = 0.035
    depth: float = 0.06
    coverage: float = 0.2
    # Tolérance du terme "bouillie translucide".
    over_weight_limit: float = 1.5
    # Angle minimal de lisibilité frontale (60 degrés).
    min_frontal_cos: float = 0.5
    # Poids du terme de diversité des photos (utilisé par l'appariement).
    dino_weight: float = 0.25


@dataclass
class TrainConfig:
    iterations: int = 1500
    phase1_iterations: int = 500
    # Appariement global toutes les N itérations (et au changement de phase).
    assignment_every: int = 250
    assignment_method: str = "hungarian"  # "hungarian" | "sinkhorn"
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iterations: int = 100
    # Conforme au protocole : les photos sont figées après la phase 2.
    # Mettre False pour continuer à réassigner pendant le raffinement.
    freeze_assignment_after_phase2: bool = True
    # Optimiseur.
    lr_mu: float = 4.0e-3
    lr_quat: float = 8.0e-3
    lr_scale: float = 5.0e-3
    lr_opacity: float = 1.5e-2
    lr_color: float = 2.0e-2
    weight_decay: float = 1.0e-5
    # Rendu.
    chunk_size: int = 1024
    background: float = 0.0
    # Journalisation / sauvegardes.
    log_every: int = 25
    preview_every: int = 500
    seed: int = 0
    device: str = "auto"
    # Nombre maximal de photos du catalogue (0 = toutes).
    catalogue_limit: int = 0
    # Optionnel : encodeur DINOv2 (téléchargement au premier usage).
    use_dino: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataConfig:
    target_path: str = ""
    catalogue_path: str = ""
    output_dir: str = "runs/photomosaic"
    image_size: int = 128
    # Caméra canonique.
    fov_deg: float = 45.0
    camera_distance: float = 4.0
    target_altitude: float = 0.0


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": asdict(self.model),
            "loss": asdict(self.loss),
            "train": asdict(self.train),
            "data": asdict(self.data),
        }


PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "model": {"num_splats": 64, "texture_size": 64, "init_depth_jitter": 0.15},
        "train": {
            "iterations": 120,
            "phase1_iterations": 40,
            "assignment_every": 40,
            "log_every": 10,
            "preview_every": 60,
            "chunk_size": 512,
        },
        "data": {"image_size": 64},
    },
    "demo": {
        "model": {"num_splats": 400, "texture_size": 128},
        "train": {
            "iterations": 1500,
            "phase1_iterations": 500,
            "assignment_every": 250,
        },
        "data": {"image_size": 128},
    },
    "full": {
        "model": {"num_splats": 900, "texture_size": 256},
        "train": {
            "iterations": 3000,
            "phase1_iterations": 1000,
            "assignment_every": 250,
        },
        "data": {"image_size": 256},
    },
}


def apply_preset(name: str) -> ExperimentConfig:
    """Construit une configuration depuis un preset nommé."""
    if name not in PRESETS:
        raise ValueError(f"Preset inconnu: {name!r}. Choix: {sorted(PRESETS)}")
    cfg = ExperimentConfig()
    for section, values in PRESETS[name].items():
        obj = getattr(cfg, section)
        for key, value in values.items():
            if not hasattr(obj, key):
                raise KeyError(f"Clé de preset inconnue: {section}.{key}")
            setattr(obj, key, value)
    return cfg
