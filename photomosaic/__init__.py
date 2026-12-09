"""Photomosaic anamorphique 3D par 2D Gaussian Splatting texturé.

Le paquet implémente un prototype PyTorch pur :
- catalogue de photos réelles et descripteurs CIELAB (+ DINOv2 optionnel) ;
- primitives planaires texturées (surfels 2DGS) ;
- rastériseur différentiable par intersection rayon-plan ;
- appariement global Sinkhorn / Hongrois ;
- entraînement alterné continu / discret et pertes anti-triche.
"""

from .camera import Camera
from .catalog import TextureCatalog
from .config import LossConfig, ModelConfig, TrainConfig
from .model import TexturedSplatModel
from .renderer import RenderOutput, render

__all__ = [
    "Camera",
    "TextureCatalog",
    "LossConfig",
    "ModelConfig",
    "TrainConfig",
    "TexturedSplatModel",
    "RenderOutput",
    "render",
]
