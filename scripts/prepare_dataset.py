#!/usr/bin/env python3
"""Prépare un sous-ensemble d'un dataset ImageFolder pour la photomosaïque.

Exemple :
    python scripts/prepare_dataset.py \
        --source data/imagenette2-160/train \
        --target data/imagenette2-160/val/n01440764/n01440764_10026.JPEG \
        --out data/imagenette_subset --count 600

Le script copie les photos (sans les redimensionner), choisit les classes de
façon équilibrée, exclut la cible du catalogue et écrit un manifeste JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Racine ImageFolder.")
    parser.add_argument("--target", required=True, help="Image cible à copier.")
    parser.add_argument("--out", required=True, help="Dossier de sortie.")
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--square-target",
        action="store_true",
        help="Recadre la cible au centre en carré (recommandé).",
    )
    parser.add_argument("--target-size", type=int, default=256)
    args = parser.parse_args()

    source = Path(args.source)
    target = Path(args.target)
    out = Path(args.out)
    if not target.exists():
        raise FileNotFoundError(target)
    out.mkdir(parents=True, exist_ok=True)
    cat_dir = out / "catalogue"
    if cat_dir.exists():
        shutil.rmtree(cat_dir)
    cat_dir.mkdir(parents=True)

    by_class: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            by_class[path.parent.name].append(path)
    if not by_class:
        raise FileNotFoundError(f"Aucune image trouvée dans {source}")

    rng = random.Random(args.seed)
    classes = sorted(by_class)
    for paths in by_class.values():
        rng.shuffle(paths)

    selected: list[tuple[str, Path]] = []
    class_indices = {name: 0 for name in classes}
    target_resolved = target.resolve()
    while len(selected) < args.count:
        progressed = False
        for name in classes:
            idx = class_indices[name]
            paths = by_class[name]
            while idx < len(paths) and (
                paths[idx].resolve() == target_resolved
                or any(paths[idx].name == old.name for _, old in selected)
            ):
                idx += 1
            if idx < len(paths):
                selected.append((name, paths[idx]))
                class_indices[name] = idx + 1
                progressed = True
                if len(selected) >= args.count:
                    break
        if not progressed:
            break

    manifest = {
        "source": str(source),
        "target": str(target),
        "count": len(selected),
        "classes": {},
        "files": [],
    }
    for name, path in selected:
        destination = cat_dir / f"{name}__{path.stem}{path.suffix.lower()}"
        shutil.copy2(path, destination)
        manifest["classes"][name] = manifest["classes"].get(name, 0) + 1
        manifest["files"].append(
            {"source": str(path), "catalogue": destination.name, "class": name}
        )

    if args.square_target:
        target_dest = out / "target.png"
        with Image.open(target) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = ImageOps.fit(
                im,
                (args.target_size, args.target_size),
                method=Image.Resampling.LANCZOS,
            )
            im.save(target_dest)
    else:
        target_dest = out / f"target{target.suffix.lower()}"
        shutil.copy2(target, target_dest)
    manifest["target_file"] = target_dest.name
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "target": str(target_dest),
                "catalogue": str(cat_dir),
                "images": len(selected),
                "classes": manifest["classes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
