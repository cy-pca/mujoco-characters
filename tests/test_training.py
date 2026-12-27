"""The torch-free parts of training/g1train: the seeded courses (libcvc's physics_g1_walk_test
draws the same ones) and the bundled rough-ground network crossing one of them on CPU MuJoCo."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "src"))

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


if __name__ == "__main__":
    unittest.main()
