"""Boucle d'entraînement hybride continu / discret."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .assignment import AssignmentResult, build_assignment
from .camera import Camera
from .catalog import DinoEncoder, TextureCatalog
from .config import ExperimentConfig
from .losses import compute_losses, ssim, to_hwc
from .model import TexturedSplatModel
from .renderer import RenderOutput, render
from .utils import save_image


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).clamp_min(1e-10)
    return float(-10.0 * torch.log10(mse).detach().cpu())


class Trainer:
    def __init__(
        self,
        model: TexturedSplatModel,
        catalog: TextureCatalog,
        cameras: Sequence[Camera],
        targets: Sequence[torch.Tensor],
        cfg: ExperimentConfig,
        output_dir: str | Path,
    ):
        if len(cameras) != len(targets) or not cameras:
            raise ValueError("Il faut au moins une caméra et une cible par caméra.")
        self.model = model
        self.catalog = catalog
        self.cameras = list(cameras)
        self.targets = [t.to(model.mu.device) for t in targets]
        self.cfg = cfg
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = model.mu.device
        self.optimizer = torch.optim.Adam(
            model.parameter_groups(cfg.train),
            weight_decay=cfg.train.weight_decay,
        )
        self.history: list[dict] = []
        self.assignment: AssignmentResult | None = None
        self.dino_encoder: DinoEncoder | None = None

        if cfg.train.use_dino and catalog.dino is not None:
            try:
                self.dino_encoder = DinoEncoder(self.device)
            except Exception as exc:  # pragma: no cover - dépend du réseau
                print(f"[warn] DINOv2 indisponible pour l'appariement ({exc})")

        (self.out_dir / "config.json").write_text(
            json.dumps(cfg.to_dict(), indent=2), encoding="utf-8"
        )
        self.catalog.save(self.out_dir / "catalog.pt")

    def _assign(self, iteration: int, force: bool = False) -> None:
        was_training = self.model.training
        self.model.eval()
        result = build_assignment(
            self.model,
            self.catalog,
            self.cameras,
            self.targets,
            method=self.cfg.train.assignment_method,
            sinkhorn_epsilon=self.cfg.train.sinkhorn_epsilon,
            sinkhorn_iterations=self.cfg.train.sinkhorn_iterations,
            dino_encoder=self.dino_encoder,
            dino_weight=self.cfg.loss.dino_weight,
        )
        self.model.set_assignment(result.ids, self.catalog.aspects[result.ids])
        self.assignment = result
        self.model.train(was_training)

        usage = result.usage.detach().cpu().tolist()
        repeated = int((result.usage > 1).sum().item())
        payload = {
            "iteration": iteration,
            "method": result.method,
            "unique_textures": int((result.usage > 0).sum().item()),
            "repeated_textures": repeated,
            "ids": result.ids.detach().cpu().tolist(),
            "names": [self.catalog.names[i] for i in result.ids.detach().cpu().tolist()],
            "usage": usage,
        }
        (self.out_dir / "last_assignment.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        print(
            f"[assign] iter={iteration} method={result.method} "
            f"photos uniques={payload['unique_textures']}/{self.catalog.size} "
            f"répétitions={repeated}"
        )

    def _render(self, camera: Camera, mode: str) -> RenderOutput:
        return render(
            self.model,
            camera,
            catalog=self.catalog,
            mode=mode,
            background=self.cfg.train.background,
            chunk_size=self.cfg.train.chunk_size,
        )

    def _save_preview(self, iteration: int, mode: str) -> None:
        with torch.no_grad():
            out = self._render(self.cameras[0], mode)
        save_image(out.color, self.out_dir / f"preview_{iteration:05d}.png")
        if iteration == 0:
            save_image(self.targets[0], self.out_dir / "target.png")
            if len(self.targets) > 1:
                for i, tgt in enumerate(self.targets[1:], start=1):
                    save_image(tgt, self.out_dir / f"target_{i}.png")

    def fit(self) -> dict:
        cfg = self.cfg.train
        start_time = time.time()
        pbar = tqdm(range(cfg.iterations), desc="2DGS photomosaic", dynamic_ncols=True)

        for it in pbar:
            assignment_open = (
                not cfg.freeze_assignment_after_phase2
                or it <= cfg.phase1_iterations
            )
            should_assign = assignment_open and (
                it == 0
                or it == cfg.phase1_iterations
                or (cfg.assignment_every > 0 and it % cfg.assignment_every == 0)
            )
            if should_assign:
                self._assign(it)

            use_texture = it >= cfg.phase1_iterations
            mode = "texture" if use_texture else "color"

            self.optimizer.zero_grad(set_to_none=True)
            total = self.model.mu.new_zeros(())
            term_acc: dict[str, float] = {}
            for camera, target in zip(self.cameras, self.targets):
                out = self._render(camera, mode)
                loss, terms = compute_losses(
                    self.model, out, target, self.cameras, self.cfg.loss
                )
                total = total + loss / len(self.cameras)
                for key, value in terms.items():
                    term_acc[key] = term_acc.get(key, 0.0) + value / len(self.cameras)

            if not torch.isfinite(total):
                raise RuntimeError(
                    f"Loss non finie à l'itération {it}. "
                    "Réduire le learning rate ou vérifier les données."
                )
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.model.gradient_clip
            )
            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f"Gradient non fini à l'itération {it} "
                    f"(norme={float(grad_norm.detach().cpu())})."
                )
            self.optimizer.step()
            self.model.clamp_parameters()
            self.model.zero_grad(set_to_none=True)

            record = {
                "iteration": it,
                "phase": 1 if not use_texture else 3,
                "loss": float(total.detach().cpu()),
                **term_acc,
            }
            self.history.append(record)
            if it % cfg.log_every == 0 or it == cfg.iterations - 1:
                pbar.set_postfix(
                    loss=f"{record['loss']:.4f}",
                    photo=f"{record['photo']:.4f}",
                    phase=record["phase"],
                )
            if cfg.preview_every > 0 and (it % cfg.preview_every == 0 or it == cfg.iterations - 1):
                self._save_preview(it, mode)

        elapsed = time.time() - start_time
        final = self.evaluate()
        final["elapsed_sec"] = elapsed
        final["iterations"] = cfg.iterations
        self._write_history()
        self.save_checkpoint()
        (self.out_dir / "metrics.json").write_text(
            json.dumps(final, indent=2), encoding="utf-8"
        )
        print(f"[done] {json.dumps(final, indent=2)}")
        return final

    def _write_history(self) -> None:
        path = self.out_dir / "history.csv"
        if not self.history:
            return
        fields = list(self.history[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.history)

    @torch.no_grad()
    def evaluate(self) -> dict:
        self.model.eval()
        metrics = {}
        for idx, (camera, target) in enumerate(zip(self.cameras, self.targets)):
            out = self._render(camera, "texture")
            target_hwc = to_hwc(target)
            metrics[f"psnr_pov{idx}"] = psnr(out.color, target_hwc)
            metrics[f"ssim_pov{idx}"] = float(
                ssim(out.color, target_hwc).detach().cpu()
            )
            metrics[f"alpha_mean_pov{idx}"] = float(out.alpha.mean().detach().cpu())
            metrics[f"weight_sum_pov{idx}"] = float(
                out.weight_sum.mean().detach().cpu()
            )
            save_image(out.color, self.out_dir / f"render_pov{idx}.png")
            save_image(target, self.out_dir / f"target_pov{idx}.png")
            if idx == 0:
                save_image(out.alpha, self.out_dir / "coverage.png")
        if self.assignment is not None:
            metrics["unique_textures"] = int((self.assignment.usage > 0).sum().item())
            metrics["repeated_textures"] = int((self.assignment.usage > 1).sum().item())
        self.model.train()
        return metrics

    def save_checkpoint(self) -> Path:
        path = self.out_dir / "checkpoint.pt"
        payload = {
            "model_state": self.model.state_dict(),
            "model_config": asdict(self.model.cfg),
            "train_config": self.cfg.to_dict(),
            "cameras": [c.to_dict() for c in self.cameras],
            "targets": [t.detach().cpu() for t in self.targets],
            "catalog_file": "catalog.pt",
            "history": self.history,
        }
        torch.save(payload, path)
        return path


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device="cpu",
) -> tuple[TexturedSplatModel, TextureCatalog, list[Camera], list[torch.Tensor], dict]:
    from .config import ModelConfig

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ModelConfig(**ckpt["model_config"])
    state = ckpt["model_state"]
    n = int(state["mu"].shape[0])
    model = TexturedSplatModel(n, model_cfg, device=device)
    model.load_state_dict(state)
    model.to(device).eval()
    catalog_path = Path(checkpoint_path).parent / ckpt.get("catalog_file", "catalog.pt")
    catalog = TextureCatalog.load(catalog_path, device=device)
    cameras = [Camera.from_dict(d, device=device) for d in ckpt["cameras"]]
    targets = [t.to(device) for t in ckpt["targets"]]
    return model, catalog, cameras, targets, ckpt
