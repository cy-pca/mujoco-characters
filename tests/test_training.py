"""The torch-free parts of training/g1train: the seeded courses (libcvc's physics_g1_walk_test
draws the same ones), the bundled rough-ground network crossing one of them on CPU MuJoCo, and
the checkpoint package's staging (and, given MJCHAR_G1_CHECKPOINTS and torch, a copy of it)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "src"))

from g1train import checkpoints as C  # noqa: E402
from g1train import evaluate as E  # noqa: E402
from g1train import model as M  # noqa: E402
from g1train.export import shapes  # noqa: E402

POLICIES = ROOT / "src" / "mjchar" / "policies"


class TestCourses(unittest.TestCase):
    def test_splitmix(self):
        # The numbers libcvc's splitmix() in physics_g1_walk_test.cpp must give too.
        np.testing.assert_allclose(E.splitmix(0, [0, 1, 2]),
                                   [0.88331081, 0.89347545, 0.02127944], atol=1e-8)
        np.testing.assert_allclose(E.splitmix(7, [5]), [0.59312396], atol=1e-8)

    def test_courses(self):
        b = E.course("blocks", 0.06, 0.25)
        self.assertEqual(b.grid.heights.shape, (33, 77))
        self.assertAlmostEqual(float(b.grid.heights.max()), 0.0580004, places=6)
        self.assertAlmostEqual(float(b.grid.heights.sum()), 0.51582, places=4)
        u = E.course("bumps", 0.04, 0.25)
        self.assertAlmostEqual(float(u.grid.heights.sum()), 1.42049, places=4)
        self.assertAlmostEqual(float(u.grid.heights[16, 30]), -0.0276097, places=6)
        self.assertEqual(E.course("flat", 0.0, 0.25).x_end, 14.0)

    def test_export_shapes(self):
        s = shapes(47, 64, 32, 12)
        self.assertEqual(s["lstm.wi"], (47, 256))
        self.assertEqual(s["layer1.w"], (32, 12))


class TestRoughNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.men = M.find_menagerie()
        except FileNotFoundError:
            raise unittest.SkipTest("no Menagerie")

    def test_crosses_bumps(self):
        # 4 cm bumps, which unitree_rl_gym's flat-ground network falls on.
        crs = E.course("bumps", 0.04, 0.25)
        out = E.Runner(self.men, crs, E.Policy(POLICIES / "g1_rough.npz")).run((0.6, 0.0, 0.0))
        self.assertTrue(out["crossed"], out)
        self.assertLess(out["cot"], 2.0)


class TestCheckpointPackage(unittest.TestCase):
    """recipes/mujoco-characters-g1-checkpoints and g1train.checkpoints, which stages it."""

    def test_picks_are_the_shipped_networks(self):
        readme = (POLICIES / "README.md").read_text(encoding="utf-8")
        for p in C.PICKS:
            row = next(r for r in readme.splitlines() if r.startswith(f"| `g1_{p.name}.npz` |"))
            self.assertIn(f"`{p.run}`, iteration {p.iteration}", row)

    def test_recipe_ships_the_picks(self):
        recipe = (C.RECIPE / "recipe.yaml").read_text(encoding="utf-8")
        guard = (C.RECIPE / "build.sh").read_text(encoding="utf-8")
        for p in C.PICKS:
            self.assertIn(f"- share/{C.PACKAGE}/{p.path}\n", recipe)
            self.assertIn(p.path, guard)
            self.assertIn(f"`{p.path}`", (C.RECIPE / "README.md").read_text(encoding="utf-8"))

    def test_stage_and_check(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            picks = []
            for p in C.PICKS:
                f = t / "runs" / p.path
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(p.run.encode())
                picks.append(C.Pick(p.run, p.iteration, p.name, C.sha256(f)))
            d = C.stage(t / "runs", t / "stage", picks)
            self.assertEqual(d, t / "stage" / "share" / C.PACKAGE)
            self.assertEqual(C.share_dir(t / "stage"), d)
            self.assertEqual(C.check_sums(d, picks), [])
            self.assertTrue((d / "rough-v1" / "config-resume-ckpt_600.json").is_file())
            self.assertTrue((d / "getup-v1" / "changes.jsonl").is_file())
            self.assertFalse((d / "rough-v1" / "curves.png").exists())
            # The pinned sums are the real checkpoints', not these.
            self.assertEqual(len(C.check_sums(d)), len(C.PICKS))
            (d / "arms-v1" / "picks.csv").write_text("changed")
            (d / "extra").write_text("x")
            self.assertEqual(C.check_sums(d, picks),
                             ["extra: not in SHA256SUMS",
                              "arms-v1/picks.csv: sha256 differs from SHA256SUMS"])
            # A run folder whose checkpoint is not the pinned one is refused.
            with self.assertRaises(SystemExit):
                C.stage(t / "runs", t / "stage2")

    def test_installed_package(self):
        # Set MJCHAR_G1_CHECKPOINTS to a prefix holding the package (or a staged tree).
        prefix = os.environ.get("MJCHAR_G1_CHECKPOINTS")
        if not prefix:
            raise unittest.SkipTest("MJCHAR_G1_CHECKPOINTS is not set")
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("no torch")
        d = C.share_dir(Path(prefix))
        self.assertEqual(C.check_sums(d), [])
        self.assertEqual(C.check_actors(d), [])


if __name__ == "__main__":
    unittest.main()
