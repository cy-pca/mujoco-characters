"""Walking tests: run with  <prefix>/python -m unittest discover -s tests  (from the repo root)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mjchar import commands as C  # noqa: E402
from mjchar import locomotion as L  # noqa: E402
from mjchar.mjcf import convert  # noqa: E402
from mjchar.robots import get_profile, menagerie_root  # noqa: E402
from mjchar.testrig import make_test_rig  # noqa: E402
from mjchar.walk_args import DEFAULT_POLICY, POLICY_NAMES  # noqa: E402

SCENE = menagerie_root() / "unitree_g1" / "scene.xml"


def walk(policy, command, seconds, scene=SCENE, correct=None, settle=3.0):
    """Mean heading-frame velocity after `settle` s, and whether the robot fell."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    w = L.Walker(m, policy, correct=correct)
    d = mujoco.MjData(m)
    w.reset(d)
    w.set_command(*command)
    got = []
    for k in range(int(seconds / w.policy.ctrl_dt)):
        w.step(d)
        if w.fallen(d):
            return None, True
        if (k + 1) * w.policy.ctrl_dt > settle:
            got.append(w.measured(d))
    return np.mean(got, 0), False


class Policies(unittest.TestCase):
    def test_bundle(self):
        self.assertEqual(set(POLICY_NAMES), set(L.POLICIES))
        self.assertEqual(DEFAULT_POLICY, L.DEFAULT_POLICY)
        # g1_getup.npz is for libcvc's g1_getup_policy; mjchar ships it but does not run it.
        for f in ("g1_rlgym.npz", "g1_rough.npz", "g1_arms.npz", "g1_getup.npz", "g1_rllab.npz",
                  "g1_playground.npz"):
            with np.load(L.POLICY_DIR / f, allow_pickle=False) as z:
                self.assertTrue(all(z[k].dtype == np.float32 for k in z.files), f)

    def test_shapes(self):
        p = L.make_policy("g1-rlgym")
        self.assertEqual(p.wi.shape, (47, 256))
        p = L.make_policy("g1-rough")
        self.assertEqual(p.wi.shape, (47, 256))
        self.assertFalse(np.array_equal(p.wi, L.make_policy("g1-rlgym").wi))
        p = L.make_policy("g1-arms")
        self.assertEqual(p.wi.shape, (65, 256))
        self.assertEqual(len(p.idx), 18)
        p = L.make_policy("g1-rllab")
        self.assertEqual(p.mlp[0][0].shape, (480, 512))
        self.assertEqual(sorted(p.idx), list(range(29)))
        p = L.make_policy("g1-playground")
        self.assertEqual(p.mlp[0][0].shape, (103, 512))
        with self.assertRaises(ValueError):
            L.make_policy("nope")


class Walking(unittest.TestCase):
    def test_stands_still(self):
        v, fell = walk(DEFAULT_POLICY, (0.0, 0.0, 0.0), 6.0)
        self.assertFalse(fell)
        self.assertLess(np.abs(v[:2]).max(), 0.05)

    def test_tracks_forward_and_turn(self):
        v, fell = walk(DEFAULT_POLICY, (0.6, 0.0, 0.5), 10.0, settle=5.0)
        self.assertFalse(fell)
        np.testing.assert_allclose(v, (0.6, 0.0, 0.5), atol=0.08)

    def test_every_policy_walks(self):
        for name in POLICY_NAMES:
            with self.subTest(policy=name):
                v, fell = walk(name, (0.5, 0.0, 0.0), 6.0, correct=None)
                self.assertFalse(fell)
                self.assertGreater(v[0], 0.3)

    def test_skinned_character_walks(self):
        tmp = Path(tempfile.mkdtemp(prefix="mjchar-walk-"))
        glb = make_test_rig(tmp / "rig.glb", "meshyrig", "A")
        xml, _, _ = convert(glb, tmp / "g1", get_profile("g1"))
        v, fell = walk(DEFAULT_POLICY, (0.5, 0.0, 0.0), 6.0, scene=xml)
        self.assertFalse(fell)
        self.assertGreater(v[0], 0.4)

    def test_retune_and_reset(self):
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        w = L.Walker(m, "g1-rlgym")
        a = w.act[L.G1_JOINTS.index("left_knee_joint")]
        self.assertEqual(m.actuator_gainprm[a, 0], 150.0)
        self.assertEqual(m.actuator_biasprm[a, 2], -4.0)
        self.assertEqual(m.opt.timestep, 0.002)
        d = mujoco.MjData(m)
        w.reset(d, (1.0, 2.0), np.pi / 2)
        self.assertAlmostEqual(w.heading(d), np.pi / 2, places=6)
        np.testing.assert_allclose(d.qpos[:2], (1.0, 2.0))
        self.assertFalse(w.fallen(d))
        np.testing.assert_allclose(w.set_command(5.0, -5.0, 5.0), (1.0, -0.5, 1.0))


class Commands(unittest.TestCase):
    def test_from_intent(self):
        # facing +Y, asked to move +Y at 0.5 m/s: straight ahead
        np.testing.assert_allclose(C.from_intent((0.0, 0.5), np.pi / 2, np.pi / 2), (0.5, 0.0, 0.0), atol=1e-12)
        # facing +X, asked to move +Y: step left
        np.testing.assert_allclose(C.from_intent((0.0, 0.3), 0.0, 0.0), (0.0, 0.3, 0.0), atol=1e-12)
        # the facing error wraps: from 170 deg to -170 deg is a 20 deg left turn
        _, _, wz = C.from_intent((0, 0), np.radians(-170), np.radians(170), k_yaw=1.0)
        self.assertAlmostEqual(wz, np.radians(20))
        self.assertEqual(C.from_intent((0, 0), 3.0, 0.0, k_yaw=5.0, max_wz=0.7)[2], 0.7)

    def test_keyboard(self):
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        w = L.Walker(m, "g1-rlgym")
        kb = C.Keyboard()
        for _ in range(15):
            kb.key(C.KEY_UP)
        kb.key(C.KEY_LEFT)
        kb.key(C.KP_7)
        kb.key(ord("W"))  # letters belong to the viewer
        self.assertEqual(kb(0.0, w, None), (1.0, 0.1, 0.2))  # forward clipped to the policy's 1.0
        self.assertIsNone(kb(0.02, w, None))
        kb.key(C.KEY_DOWN)
        self.assertEqual(kb(0.04, w, None)[0], 0.9)
        kb.key(C.KEY_HOME)
        self.assertEqual(kb(0.06, w, None), (0.0, 0.0, 0.0))

    def test_script_and_waypoints(self):
        s = C.Script([{"seconds": 1.0, "vx": 0.5}, {"seconds": 2.0, "wz": -0.4, "label": "turn"}])
        self.assertEqual(s.at(0.5), (0.5, 0.0, 0.0))
        self.assertEqual(s.at(1.5), (0.0, 0.0, -0.4))
        self.assertEqual(s.label(2.9), "turn")
        self.assertEqual(s.at(3.5), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(C.TOUR.duration, 48.0)
        self.assertEqual(C.Waypoints.parse("1,0 2,-2.5;0,2"), [(1.0, 0.0), (2.0, -2.5), (0.0, 2.0)])

    def test_waypoints_reach(self):
        m = mujoco.MjModel.from_xml_path(str(SCENE))
        w = L.Walker(m)
        d = mujoco.MjData(m)
        w.reset(d)
        src = C.Waypoints([(1.5, 0.0), (1.5, 1.5)])
        for k in range(int(25 / 0.02)):
            w.set_command(*src(k * 0.02, w, d))
            w.step(d)
            self.assertFalse(w.fallen(d))
        self.assertEqual(src.index, 2)


if __name__ == "__main__":
    unittest.main()
