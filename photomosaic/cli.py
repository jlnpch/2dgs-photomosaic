"""Interface en ligne de commande du prototype."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .camera import orbit_camera, primary_camera
from .catalog import load_catalogue
from .config import ExperimentConfig, apply_preset
from .model import TexturedSplatModel
from .synthetic import generate_demo
from .trainer import Trainer, load_model_from_checkpoint
from .utils import load_target, save_json
from .visualize import render_orbit


def _device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cmd_demo(args: argparse.Namespace) -> None:
    info = generate_demo(args.out, count=args.count, image_size=args.size, seed=args.seed)
    print(json.dumps(info, indent=2))


def _override(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    if args.splats is not None:
        cfg.model.num_splats = args.splats
    if args.texture_size is not None:
        cfg.model.texture_size = args.texture_size
    if args.max_scale is not None:
        cfg.model.max_scale = args.max_scale
    if args.init_opacity is not None:
        cfg.model.init_opacity = args.init_opacity
    if args.image_size is not None:
        cfg.data.image_size = args.image_size
    if args.iterations is not None:
        cfg.train.iterations = args.iterations
    if args.phase1 is not None:
        cfg.train.phase1_iterations = args.phase1
    if args.assignment_every is not None:
        cfg.train.assignment_every = args.assignment_every
    if args.chunk_size is not None:
        cfg.train.chunk_size = args.chunk_size
    if args.assignment_method is not None:
        cfg.train.assignment_method = args.assignment_method
    if args.reassign_phase3:
        cfg.train.freeze_assignment_after_phase2 = False
    if args.catalogue_limit is not None:
        cfg.train.catalogue_limit = args.catalogue_limit
    if args.coverage_weight is not None:
        cfg.loss.coverage = args.coverage_weight
    if args.angle_weight is not None:
        cfg.loss.angle = args.angle_weight
    if args.no_dino:
        cfg.train.use_dino = False
    elif args.dino:
        cfg.train.use_dino = True
    if args.seed is not None:
        cfg.train.seed = args.seed
    for flag, field in (
        ("no_over", "over"),
        ("no_ratio", "ratio"),
        ("no_angle", "angle"),
        ("no_depth", "depth"),
        ("no_coverage", "coverage"),
    ):
        if getattr(args, flag):
            setattr(cfg.loss, field, 0.0)
    cfg.train.device = args.device
    cfg.data.fov_deg = args.fov
    cfg.data.camera_distance = args.distance


def cmd_train(args: argparse.Namespace) -> None:
    cfg = apply_preset(args.preset)
    _override(cfg, args)
    _seed(cfg.train.seed)
    device = _device(cfg.train.device)
    print(f"[device] {device}")

    target = load_target(args.target, size=cfg.data.image_size).to(device)
    h = w = cfg.data.image_size
    cam0 = primary_camera(
        h,
        w,
        fov_deg=cfg.data.fov_deg,
        distance=cfg.data.camera_distance,
        altitude=cfg.data.target_altitude,
        device=device,
    )
    cameras = [cam0]
    targets = [target]
    if args.second_target:
        angle = args.second_angle
        cam1 = orbit_camera(
            angle,
            height=h,
            width=w,
            fov_deg=cfg.data.fov_deg,
            radius=cfg.data.camera_distance,
            device=device,
        )
        cameras.append(cam1)
        targets.append(load_target(args.second_target, size=cfg.data.image_size).to(device))

    cache = Path(args.out) / "catalog_cache.pt"
    catalog = load_catalogue(
        args.catalogue,
        texture_size=cfg.model.texture_size,
        limit=cfg.train.catalogue_limit,
        device=device,
        use_dino=cfg.train.use_dino,
        cache_path=cache,
    )
    if catalog.size < cfg.model.num_splats:
        print(
            f"[warn] catalogue ({catalog.size}) plus petit que le nombre de splats "
            f"({cfg.model.num_splats}); certaines photos seront répétées."
        )

    model = TexturedSplatModel(cfg.model.num_splats, cfg.model, device=device)
    model.initialize_from_camera(cam0, target)

    trainer = Trainer(model, catalog, cameras, targets, cfg, args.out)
    metrics = trainer.fit()

    if args.orbit_frames > 0:
        info = render_orbit(
            model,
            catalog,
            width=w,
            height=h,
            out_dir=Path(args.out) / "orbit",
            frames=args.orbit_frames,
            fov_deg=cfg.data.fov_deg,
            radius=cfg.data.camera_distance,
            elevation_deg=args.orbit_elevation,
            chunk_size=cfg.train.chunk_size,
            background=cfg.train.background,
        )
        save_json(info, Path(args.out) / "orbit.json")
        print(json.dumps(info, indent=2))
    print("Métriques finales:", json.dumps(metrics, indent=2))


def cmd_orbit(args: argparse.Namespace) -> None:
    device = _device(args.device)
    model, catalog, cameras, _targets, ckpt = load_model_from_checkpoint(
        args.checkpoint, device=device
    )
    cam = cameras[0]
    info = render_orbit(
        model,
        catalog,
        width=cam.width,
        height=cam.height,
        out_dir=args.out,
        frames=args.frames,
        fov_deg=cam.fov_deg,
        radius=args.radius or float(cam.center.norm()),
        elevation_deg=args.elevation,
        chunk_size=args.chunk_size,
        background=args.background,
    )
    save_json(info, Path(args.out) / "orbit.json")
    print(json.dumps(info, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photomosaic",
        description="Photomosaïque anamorphique 3D par 2D Gaussian Splatting texturé.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Génère un jeu de données synthétique.")
    demo.add_argument("--out", default="assets/demo")
    demo.add_argument("--count", type=int, default=120)
    demo.add_argument("--size", type=int, default=256)
    demo.add_argument("--seed", type=int, default=7)
    demo.set_defaults(func=cmd_demo)

    train = sub.add_parser("train", help="Entraîne une photomosaïque.")
    train.add_argument("--target", required=True)
    train.add_argument("--catalogue", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--preset", choices=["quick", "demo", "full"], default="quick")
    train.add_argument("--splats", type=int)
    train.add_argument("--iterations", type=int)
    train.add_argument("--phase1", type=int)
    train.add_argument("--assignment-every", type=int)
    train.add_argument("--assignment-method", choices=["hungarian", "sinkhorn", "sinkhorn+hungarian"])
    train.add_argument(
        "--reassign-phase3",
        action="store_true",
        help="Continue l'appariement discret pendant le raffinement (hors protocole).",
    )
    train.add_argument("--image-size", type=int)
    train.add_argument("--texture-size", type=int)
    train.add_argument("--max-scale", type=float)
    train.add_argument("--init-opacity", type=float)
    train.add_argument("--coverage-weight", type=float)
    train.add_argument("--angle-weight", type=float)
    train.add_argument("--chunk-size", type=int)
    train.add_argument("--catalogue-limit", type=int)
    train.add_argument("--device", default="auto")
    train.add_argument("--fov", type=float, default=45.0)
    train.add_argument("--distance", type=float, default=4.0)
    train.add_argument("--dino", action="store_true", help="Active DINOv2 (téléchargement).")
    train.add_argument("--no-dino", action="store_true")
    train.add_argument("--seed", type=int)
    train.add_argument("--no-over", action="store_true", help="Ablation L_over.")
    train.add_argument("--no-ratio", action="store_true", help="Ablation L_ratio.")
    train.add_argument("--no-angle", action="store_true", help="Ablation L_angle.")
    train.add_argument("--no-depth", action="store_true", help="Ablation L_depth.")
    train.add_argument("--no-coverage", action="store_true", help="Ablation couverture.")
    train.add_argument("--orbit-frames", type=int, default=32)
    train.add_argument("--orbit-elevation", type=float, default=10.0)
    train.add_argument("--second-target")
    train.add_argument("--second-angle", type=float, default=45.0)
    train.set_defaults(func=cmd_train)

    orbit = sub.add_parser("orbit", help="Rend une vidéo orbitale depuis un checkpoint.")
    orbit.add_argument("--checkpoint", required=True)
    orbit.add_argument("--out", default=None)
    orbit.add_argument("--frames", type=int, default=72)
    orbit.add_argument("--radius", type=float)
    orbit.add_argument("--elevation", type=float, default=10.0)
    orbit.add_argument("--chunk-size", type=int, default=1024)
    orbit.add_argument("--background", type=float, default=0.0)
    orbit.add_argument("--device", default="auto")
    orbit.set_defaults(func=cmd_orbit)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "orbit":
        if args.out is None:
            args.out = str(Path(args.checkpoint).parent / "orbit")
    args.func(args)


if __name__ == "__main__":
    main()
