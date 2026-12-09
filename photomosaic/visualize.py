"""Rendus de contrôle : caméra orbitale, planche contact, vidéo."""

from __future__ import annotations

from pathlib import Path

import torch

from .camera import orbit_camera
from .catalog import TextureCatalog
from .model import TexturedSplatModel
from .renderer import render
from .utils import contact_sheet, encode_video, save_image


@torch.no_grad()
def render_orbit(
    model: TexturedSplatModel,
    catalog: TextureCatalog,
    width: int,
    height: int,
    out_dir: str | Path,
    frames: int = 48,
    fov_deg: float = 45.0,
    radius: float = 4.0,
    elevation_deg: float = 10.0,
    chunk_size: int = 1024,
    background: float = 0.0,
    make_video: bool = True,
) -> dict[str, str | int | bool]:
    """Rend une rotation complète autour du nuage, à 360 degrés."""
    out = Path(out_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(frames):
        angle = 360.0 * i / frames
        camera = orbit_camera(
            angle,
            height=height,
            width=width,
            fov_deg=fov_deg,
            radius=radius,
            elevation_deg=elevation_deg,
            device=model.mu.device,
            dtype=model.mu.dtype,
        )
        rendered = render(
            model,
            camera,
            catalog=catalog,
            mode="texture",
            background=background,
            chunk_size=chunk_size,
        )
        path = frames_dir / f"{i:05d}.png"
        save_image(rendered.color, path)
        paths.append(path)

    sheet = out / "orbit_contact_sheet.png"
    contact_sheet(paths, sheet, cols=min(6, frames), thumb=256)
    video_path = out / "orbit.mp4"
    encoded = encode_video(frames_dir, video_path) if make_video else False
    return {
        "frames": len(paths),
        "frames_dir": str(frames_dir),
        "contact_sheet": str(sheet),
        "video": str(video_path) if encoded else "",
        "video_encoded": encoded,
    }
