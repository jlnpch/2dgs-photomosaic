"""Utilitaires I/O et visualisation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def tensor_to_numpy(image: torch.Tensor) -> np.ndarray:
    """(H,W), (H,W,1) ou (H,W,3) dans [0,1] -> uint8 RGB."""
    arr = image.detach().cpu().float()
    if arr.ndim == 2:
        arr = arr.unsqueeze(-1)
    if arr.shape[-1] == 1:
        arr = arr.repeat(1, 1, 3)
    if arr.shape[0] == 3 and arr.ndim == 3 and arr.shape[-1] != 3:
        arr = arr.permute(1, 2, 0)
    arr = arr.clamp(0.0, 1.0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tensor_to_numpy(image)).save(path)


def load_target(path: str | Path, size: int) -> torch.Tensor:
    from .catalog import load_image_float

    image, _ = load_image_float(path, size)
    return image


def contact_sheet(paths: list[Path], out: Path, cols: int = 4, thumb: int = 256) -> None:
    if not paths:
        return
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (0, 0, 0))
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            im = im.convert("RGB")
            scale = min(thumb / im.width, thumb / im.height)
            new_size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
            im = im.resize(new_size, Image.Resampling.LANCZOS)
            x = (i % cols) * thumb + (thumb - im.width) // 2
            y = (i // cols) * thumb + (thumb - im.height) // 2
            sheet.paste(im, (x, y))
    sheet.save(out)


def encode_video(frames_dir: str | Path, out_path: str | Path, fps: int = 24) -> bool:
    """Encode un dossier PNG en MP4 si ffmpeg est disponible."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    frames = sorted(Path(frames_dir).glob("*.png"))
    if not frames:
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(Path(frames_dir) / "%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def save_json(data: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
