"""Jeu de données synthétique pour les premiers tests hors ligne.

Le catalogue imite des photographies variées (formats, dégradés, formes,
textures) et la cible est un portrait graphique à fort contraste. Les
couleurs du catalogue sont ancrées sur la palette locale de la cible afin
que l'appariement colorimétrique ait un sens.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _portrait(size: int = 512, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / (w - 1)
    y = yy / (h - 1)

    # Fond : dégradé bleu nuit -> magenta chaud, avec vignette.
    top = np.array([0.05, 0.12, 0.28], dtype=np.float32)
    bottom = np.array([0.46, 0.10, 0.24], dtype=np.float32)
    img = top[None, None, :] * (1 - y[..., None]) + bottom[None, None, :] * y[..., None]
    glow = np.exp(-(((x - 0.78) ** 2 + (y - 0.18) ** 2) / 0.055))
    img = img + glow[..., None] * np.array([0.65, 0.45, 0.18], dtype=np.float32)
    vignette = 1.0 - 0.55 * (((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.5) ** 1.4
    img *= vignette[..., None]

    def ellipse(cx, cy, rx, ry):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0

    # Épaules / buste.
    shirt = ellipse(0.5, 0.94, 0.42, 0.30)
    img[shirt] = np.array([0.12, 0.23, 0.34], dtype=np.float32)
    collar = ellipse(0.5, 0.76, 0.16, 0.10)
    img[collar] = np.array([0.82, 0.73, 0.60], dtype=np.float32)

    # Cou.
    neck = ellipse(0.5, 0.66, 0.105, 0.19)
    img[neck] = np.array([0.74, 0.48, 0.34], dtype=np.float32)

    # Cheveux (masse sombre derrière le visage).
    hair = ellipse(0.5, 0.40, 0.315, 0.355)
    img[hair] = np.array([0.045, 0.030, 0.035], dtype=np.float32)
    hair_shine = ellipse(0.39, 0.27, 0.12, 0.075)
    img[hair_shine] = np.array([0.20, 0.12, 0.10], dtype=np.float32)

    # Visage.
    face = ellipse(0.5, 0.46, 0.235, 0.30)
    skin = np.array([0.86, 0.60, 0.43], dtype=np.float32)
    shade = 0.78 + 0.22 * np.clip(1.0 - ((x - 0.42) ** 2 + (y - 0.38) ** 2) / 0.15, 0, 1)
    face_rgb = skin[None, None, :] * shade[..., None]
    img[face] = face_rgb[face]

    # Oreilles.
    for cx in (0.255, 0.745):
        ear = ellipse(cx, 0.48, 0.045, 0.075)
        img[ear] = np.array([0.72, 0.44, 0.31], dtype=np.float32)

    # Sourcils.
    for cx, tilt in ((0.405, -0.012), (0.595, 0.012)):
        brow = ellipse(cx, 0.415 + tilt, 0.065, 0.018)
        img[brow] = np.array([0.10, 0.055, 0.04], dtype=np.float32)

    # Yeux : sclère, iris, pupille.
    for cx in (0.405, 0.595):
        sclera = ellipse(cx, 0.462, 0.058, 0.028)
        img[sclera] = np.array([0.93, 0.90, 0.84], dtype=np.float32)
        iris = ellipse(cx, 0.462, 0.032, 0.030)
        img[iris] = np.array([0.08, 0.33, 0.30], dtype=np.float32)
        pupil = ellipse(cx, 0.462, 0.014, 0.017)
        img[pupil] = np.array([0.02, 0.015, 0.02], dtype=np.float32)
        glint = ellipse(cx - 0.010, 0.453, 0.007, 0.007)
        img[glint] = np.array([0.98, 0.98, 0.95], dtype=np.float32)

    # Nez et bouche.
    nose = ellipse(0.5, 0.545, 0.045, 0.060)
    img[nose] = np.array([0.78, 0.46, 0.32], dtype=np.float32)
    lips = ellipse(0.5, 0.625, 0.090, 0.028)
    img[lips] = np.array([0.55, 0.10, 0.14], dtype=np.float32)
    lips_low = ellipse(0.5, 0.640, 0.075, 0.020)
    img[lips_low] = np.array([0.72, 0.20, 0.22], dtype=np.float32)

    # Petites touches texturées (grain).
    grain = rng.normal(0, 0.018, size=(h, w, 1)).astype(np.float32)
    img = np.clip(img + grain, 0.0, 1.0)
    return img


def _photo(h: int, w: int, base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / max(w - 1, 1)
    y = yy / max(h - 1, 1)
    angle = rng.uniform(0, 2 * np.pi)
    gx = np.cos(angle) * (x - 0.5) + np.sin(angle) * (y - 0.5)
    gradient = 0.72 + 0.55 * (gx + 0.7)
    img = base[None, None, :] * gradient[..., None]

    # Quelques formes et bandes, avec des couleurs issues de la palette.
    for _ in range(rng.integers(3, 8)):
        kind = rng.integers(0, 3)
        color = np.clip(base * rng.uniform(0.35, 1.65) + rng.uniform(-0.18, 0.18, 3), 0, 1)
        if kind == 0:
            cx, cy = rng.uniform(0.05, 0.95, 2)
            rx, ry = rng.uniform(0.05, 0.35, 2)
            mask = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
        elif kind == 1:
            x0, y0 = rng.uniform(0.0, 0.8, 2)
            x1, y1 = x0 + rng.uniform(0.08, 0.5), y0 + rng.uniform(0.08, 0.5)
            mask = (x >= x0) & (x <= min(x1, 1.0)) & (y >= y0) & (y <= min(y1, 1.0))
        else:
            freq = rng.uniform(4.0, 18.0)
            phase = rng.uniform(0, 2 * np.pi)
            band = np.sin(freq * (x * np.cos(angle) + y * np.sin(angle)) + phase)
            mask = band > rng.uniform(0.55, 0.95)
        alpha = rng.uniform(0.35, 0.9)
        img = img * (1 - alpha * mask[..., None]) + color[None, None, :] * alpha * mask[..., None]

    # Bord sombre / vignette, comme une photo imprimée.
    edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
    frame = np.clip(edge / 0.045, 0, 1)[..., None]
    img = img * (0.55 + 0.45 * frame)
    noise = rng.normal(0, 0.012, size=(h, w, 1)).astype(np.float32)
    return np.clip(img + noise, 0, 1)


def generate_demo(
    out_dir: str | Path,
    count: int = 120,
    image_size: int = 256,
    seed: int = 7,
) -> dict[str, str | int]:
    """Génère ``target.png`` et un dossier ``catalogue/``."""
    out = Path(out_dir)
    cat_dir = out / "catalogue"
    cat_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    portrait = _portrait(size=max(512, image_size * 2), seed=seed)
    target_im = Image.fromarray((portrait * 255).astype(np.uint8))
    target_im = target_im.resize((image_size, image_size), Image.Resampling.LANCZOS)
    target_path = out / "target.png"
    target_im.save(target_path)

    # Seconde vue cible pour le test d'anamorphose multi-POV.
    portrait2 = _portrait(size=max(512, image_size * 2), seed=seed + 13)
    target2_path = out / "target_second.png"
    Image.fromarray((portrait2 * 255).astype(np.uint8)).resize(
        (image_size, image_size), Image.Resampling.LANCZOS
    ).save(target2_path)

    # Palette 5x5 de la cible : chaque photo est ancrée sur une couleur locale.
    palette_im = target_im.resize((5, 5), Image.Resampling.BILINEAR)
    palette = np.asarray(palette_im).astype(np.float32) / 255.0
    palette = palette.reshape(-1, 3)

    formats = [(1, 1), (4, 3), (3, 4), (3, 2), (2, 3), (16, 10), (10, 16)]
    for i in range(count):
        base = palette[rng.integers(0, len(palette))]
        base = np.clip(base * rng.uniform(0.82, 1.18) + rng.normal(0, 0.035, 3), 0, 1)
        ar_w, ar_h = formats[int(rng.integers(0, len(formats)))]
        h = int(rng.integers(220, 300))
        w = max(160, int(round(h * ar_w / ar_h)))
        photo = _photo(h, w, base, rng)
        Image.fromarray((photo * 255).astype(np.uint8)).save(
            cat_dir / f"photo_{i:04d}.png"
        )

    return {
        "target": str(target_path),
        "second_target": str(target2_path),
        "catalogue": str(cat_dir),
        "count": count,
        "image_size": image_size,
    }
