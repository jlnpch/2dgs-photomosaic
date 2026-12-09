"""Tests unitaires du prototype (CPU, sans téléchargement)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from photomosaic.assignment import solve_assignment
from photomosaic.camera import primary_camera
from photomosaic.catalog import load_catalogue
from photomosaic.color import lab_grid, rgb_to_lab
from photomosaic.config import ExperimentConfig
from photomosaic.model import TexturedSplatModel
from photomosaic.renderer import render
from photomosaic.synthetic import generate_demo
from photomosaic.trainer import Trainer


class CameraTests(unittest.TestCase):
    def test_projection_roundtrip(self):
        cam = primary_camera(24, 32, device="cpu")
        pixels = torch.tensor([[0.0, 0.0], [31.0, 23.0], [16.0, 12.0]])
        depths = torch.tensor([4.0, 3.0, 5.0])
        points = cam.unproject(pixels, depths)
        pixels2, depths2 = cam.project(points)
        torch.testing.assert_close(pixels2, pixels, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(depths2, depths, atol=1e-4, rtol=1e-4)


class ColorTests(unittest.TestCase):
    def test_lab_white_and_black(self):
        rgb = torch.tensor([[[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]]])
        lab = rgb_to_lab(rgb)
        self.assertAlmostEqual(float(lab[..., 0, 0]), 100.0, places=2)
        self.assertAlmostEqual(float(lab[..., 1, 0]), 0.0, places=2)
        self.assertAlmostEqual(float(lab[..., 0, 1]), 0.0, places=2)


class RendererTests(unittest.TestCase):
    def test_render_shapes_and_gradients(self):
        torch.manual_seed(0)
        cam = primary_camera(24, 24, device="cpu")
        target = torch.rand(3, 24, 24)
        model = TexturedSplatModel(12, ExperimentConfig().model, device="cpu")
        model.initialize_from_camera(cam, target)
        catalog = load_catalogue(
            _make_catalog_dir(),
            texture_size=16,
            device="cpu",
            limit=12,
        )
        out = render(model, cam, catalog, mode="texture", chunk_size=128)
        self.assertEqual(tuple(out.color.shape), (24, 24, 3))
        self.assertEqual(tuple(out.alpha.shape), (24, 24, 1))
        self.assertTrue(torch.isfinite(out.color).all())
        self.assertTrue(torch.isfinite(out.depth).all())
        (out.color.mean() + out.alpha.mean() + out.depth.mean()).backward()
        for name in ("mu", "quat", "log_scales", "opacity_logit"):
            grad = getattr(model, name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)

    def test_edge_on_plane_gradient_is_finite(self):
        torch.manual_seed(3)
        cam = primary_camera(16, 16, device="cpu")
        model = TexturedSplatModel(4, ExperimentConfig().model, device="cpu")
        target = torch.rand(3, 16, 16)
        model.initialize_from_camera(cam, target)
        # Rend plusieurs plans presque parallèles au rayon.
        model.mu.data.copy_(torch.tensor([
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.2, 0.4],
            [0.2, -0.5, -0.4],
        ]))
        q = torch.tensor([0.5, 0.5, 0.5, 0.5]).repeat(4, 1)
        model.quat.data.copy_(q)
        out = render(model, cam, mode="color", chunk_size=64)
        (out.color.mean() + out.alpha.mean() + out.depth.mean()).backward()
        self.assertTrue(torch.isfinite(model.mu.grad).all())


class AssignmentTests(unittest.TestCase):
    def test_assignment_has_no_repetition_when_possible(self):
        torch.manual_seed(2)
        cost = torch.rand(6, 15)
        for method in ("hungarian", "sinkhorn"):
            ids, _ = solve_assignment(cost, method=method, sinkhorn_iterations=40)
            self.assertEqual(ids.shape, (6,))
            self.assertEqual(len(set(ids.tolist())), 6, method)
            self.assertTrue(all(0 <= int(i) < 15 for i in ids))


class TrainingSmokeTests(unittest.TestCase):
    def test_tiny_training(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            demo = generate_demo(tmp, count=12, image_size=32, seed=2)
            catalog = load_catalogue(demo["catalogue"], texture_size=12, device="cpu")
            target = torch.rand(3, 24, 24)  # remplacé juste après par la vraie cible
            from photomosaic.utils import load_target

            target = load_target(demo["target"], size=24)
            cam = primary_camera(24, 24, device="cpu")
            cfg = ExperimentConfig()
            cfg.model.num_splats = 12
            cfg.model.texture_size = 12
            cfg.train.iterations = 5
            cfg.train.phase1_iterations = 2
            cfg.train.assignment_every = 2
            cfg.train.log_every = 10
            cfg.train.preview_every = 0
            cfg.train.chunk_size = 256
            model = TexturedSplatModel(12, cfg.model, device="cpu")
            model.initialize_from_camera(cam, target)
            trainer = Trainer(model, catalog, [cam], [target], cfg, Path(tmp) / "run")
            metrics = trainer.fit()
            self.assertTrue(Path(tmp, "run", "checkpoint.pt").exists())
            self.assertEqual(metrics["unique_textures"], 12)
            self.assertTrue(torch.isfinite(torch.tensor(metrics["psnr_pov0"])))


_CATALOG_CACHE: Path | None = None


def _make_catalog_dir() -> Path:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        tmp = Path(tempfile.mkdtemp(prefix="pm_catalog_"))
        generate_demo(tmp, count=12, image_size=32, seed=1)
        _CATALOG_CACHE = tmp / "catalogue"
    return _CATALOG_CACHE


if __name__ == "__main__":
    unittest.main()
