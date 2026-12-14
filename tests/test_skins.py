"""The ready-made skins in skins/ are what the code writes today, and they read as the G1's skins."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mjchar.robots import get_profile, menagerie_root  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_skins", ROOT / "tools" / "make_skins.py")
make_skins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_skins)


class PackagedSkins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mjchar-skins-test-")
        cls.fresh = make_skins.build(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_skins_match_a_fresh_build(self):
        for f in self.fresh:
            with self.subTest(file=f.name):
                packaged = make_skins.SKINS / f.name
                self.assertTrue(packaged.is_file(), f"{packaged} is missing: run tools/make_skins.py")
                self.assertTrue(make_skins.same_file(packaged, f), f"{f.name} is out of date: run tools/make_skins.py")

    def test_mannequin_is_a_textured_g1_skin(self):
        skin = make_skins.read_skn(make_skins.SKINS / "g1_mannequin.skn")
        nvert = len(skin["vertices"]) // 3
        self.assertGreater(nvert, 1000)
        # One texcoord per vertex, so the texture applies.
        self.assertEqual(len(skin["texcoords"]), 2 * nvert)
        self.assertTrue(((skin["faces"] >= 0) & (skin["faces"] < nvert)).all())
        # Every bone is a body of the Menagerie's G1, and every vertex is weighted.
        g1 = mujoco.MjModel.from_xml_path(str(menagerie_root() / get_profile("g1").model_dir / "g1.xml"))
        bodies = {g1.body(i).name for i in range(g1.nbody)}
        weight = [0.0] * nvert
        for name, _pose, ids, weights in skin["bones"]:
            self.assertIn(name, bodies)
            for i, w in zip(ids, weights):
                weight[i] += float(w)
        self.assertTrue(all(abs(w - 1.0) < 1e-3 for w in weight))


if __name__ == "__main__":
    unittest.main()
