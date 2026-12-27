"""Run G1 walking policies the way libcvc runs them, on CPU MuJoCo, over test courses.

libcvc's cvc::physics::g1_walker evaluates its policy in double precision over float32 weights,
behind g1_walk_controller: commands clipped to vx -0.8..1, vy +-0.5, wz +-1, ramped at
(1.5, 1.5, 3) per second, plus an integral term on the low-passed tracking error. This does the
same (without the stand mode, which only acts at a zero command) on the same model (model.py),
with MuJoCo 4.0.0 on the CPU, and books the motors' draw as g1_power_unitree() does: positive
mechanical power, copper loss b tau^2 per joint, and a 107.2 W idle draw.

  python -m g1train.evaluate --policy a.npz [b.npz ...] [--res 0.25] [--seeds 4]

A course runs along +x: 3 m of flat ground, a feature (bumps, waves, a hill, steps, blocks) for
`length` metres, then flat ground. The robot is told to walk forward at `speed` for as long as it
takes to cross; it passes if it reaches the far side without falling.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import model as M
from .model import ARM_IDX, ARM_POSE

CMD_MIN = np.array([-0.8, -0.5, -1.0])
CMD_MAX = np.array([1.0, 0.5, 1.0])
ACCEL = np.array([1.5, 1.5, 3.0])
KI = np.array([0.8, 0.8, 1.2])
CLAMP = np.array([0.3, 0.3, 0.5])
TAU = 0.4
ERR_CLIP = np.array([0.25, 0.25, 0.3])
PERIOD = 0.8

# g1_power_unitree(): copper b per joint (W / (N m)^2) and the idle draw.
_ARM = [0.4184, 0.3563, 0.2799, 0.3942]
_ARM25 = sum(_ARM) / 4.0
_cu = lambda t: _ARM25 * (25.0 / t) ** 2
_LEG_B = [_cu(88.0), _cu(139.0), _cu(88.0), _cu(139.0), _cu(50.0), _cu(50.0)]
COPPER = np.array(_LEG_B * 2 + [_cu(88.0), _cu(50.0), _cu(50.0)]
                  + [0.4184, 0.3563, 0.2799, 0.3942, _ARM25, 0.3768, 0.3768] * 2)
IDLE = 107.2


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class Policy:
    """An LSTM policy in libcvc's layout (an .npz), evaluated in float64."""

    def __init__(self, path):
        z = np.load(path)
        self.path = str(path)
        self.wi = z["lstm.wi"].astype(np.float64)
        self.wh = z["lstm.wh"].astype(np.float64)
        self.b = z["lstm.b"].astype(np.float64)
        self.w0 = z["layer0.w"].astype(np.float64)
        self.b0 = z["layer0.b"].astype(np.float64)
        self.w1 = z["layer1.w"].astype(np.float64)
        self.b1 = z["layer1.b"].astype(np.float64)
        self.units = self.wh.shape[0]
        self.n_act = self.w1.shape[1]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.units)
        self.c = np.zeros(self.units)
        self.last = np.zeros(self.n_act)

    def act(self, x):
        u = self.units
        a = x @ self.wi + self.h @ self.wh + self.b
        i, f, g, o = a[:u], a[u:2 * u], a[2 * u:3 * u], a[3 * u:]
        self.c = _sig(f) * self.c + _sig(i) * np.tanh(g)
        self.h = _sig(o) * np.tanh(self.c)
        y = _elu(self.h @ self.w0 + self.b0)
        self.last = y @ self.w1 + self.b1
        return self.last


@dataclass
class Course:
    name: str
    grid: M.Grid
    x_end: float  # where the robot has crossed


def splitmix(seed: int, k: np.ndarray) -> np.ndarray:
    """Uniform [0, 1) numbers k of stream `seed` (SplitMix64 of seed * golden + k * c1): libcvc's
    physics_g1_walk_test draws the same ones, so its courses are these."""
    with np.errstate(over="ignore"):
        z = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
             + np.asarray(k, dtype=np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
             + np.uint64(0x9E3779B97F4A7C15))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


class Draws:
    """A stream of uniform numbers: draws 0, 1, 2, ... of stream `seed`."""

    def __init__(self, seed: int):
        self.seed, self.k = seed, 0

    def uniform(self, lo, hi, n=None):
        m = 1 if n is None else int(np.prod(n))
        u = splitmix(self.seed, np.arange(self.k, self.k + m))
        self.k += m
        v = lo + (hi - lo) * u
        return float(v[0]) if n is None else v.reshape(n)


def course(feature: str, size: float, res: float, length: float = 10.0, seed: int = 0) -> Course:
    """A strip along +x: flat to x = 3, the feature to 3 + length, flat to 3 + length + 4."""
    rng = Draws(seed)
    x0, y0 = -2.0, -4.0
    nx = int(round((length + 9.0) / res)) + 1
    ny = int(round(8.0 / res)) + 1
    x = x0 + np.arange(nx) * res
    y = y0 + np.arange(ny) * res
    X, Y = np.meshgrid(x, y)
    s = np.clip(X - 3.0, 0.0, length)  # along the feature
    inside = (X > 3.0) & (X < 3.0 + length)
    z = np.zeros_like(X)
    if feature == "flat":
        pass
    elif feature == "bumps":  # +- size, every cell
        z = np.where(inside, rng.uniform(-size, size, X.shape), 0.0)
    elif feature == "waves":  # crossed waves of amplitude size
        z = np.where(inside, 0.5 * size * (np.sin(1.3 * X) + np.sin(0.9 * Y + 1.0)), 0.0)
    elif feature == "hill":  # up at `size` degrees for a third, level, down for a third
        t = math.tan(math.radians(size))
        third = length / 3.0
        z = t * np.minimum(s, third) - t * np.clip(s - 2 * third, 0.0, third)
    elif feature == "valley":
        t = math.tan(math.radians(size))
        third = length / 3.0
        z = -(t * np.minimum(s, third) - t * np.clip(s - 2 * third, 0.0, third))
    elif feature == "steps":  # up steps of `size` m every 0.5 m for half, then down
        k = np.floor(s / 0.5)
        n = int(length / 0.5 / 2)
        z = size * np.minimum(k, n) - size * np.clip(k - n, 0, n)
        z = np.where(X < 3.0, 0.0, z)
    elif feature == "blocks":
        for _ in range(int(length * 3)):
            w, l = rng.uniform(0.3, 1.0), rng.uniform(0.3, 1.0)
            cx, cy = rng.uniform(3.0, 3.0 + length), rng.uniform(-3.0, 3.0)
            m = (np.abs(X - cx) < w / 2) & (np.abs(Y - cy) < l / 2)
            z[m] = rng.uniform(-size, size)
    else:
        raise ValueError(feature)
    return Course(f"{feature}({size:g})", M.Grid(z, x0, y0, res, res), 3.0 + length + 1.0)


class Runner:
    """One robot on one course, stepped as libcvc's g1_walker steps it."""

    def __init__(self, menagerie, crs: Course, policy: Policy):
        self.r = M.build(menagerie, crs.grid, sensors=False)
        self.m = self.r.model
        self.d = mujoco.MjData(self.m)
        self.crs = crs
        self.p = policy
        self.mass = M.total_mass(self.m)

    def run(self, cmd, max_time=None, y=0.0, yaw=0.0):
        m, d, r, p = self.m, self.d, self.r, self.p
        mujoco.mj_resetData(m, d)
        ground = float(self.crs.grid.height(0.0, y))
        d.qpos[0], d.qpos[1], d.qpos[2] = 0.0, y, ground + 0.7842 + 0.003
        d.qpos[3], d.qpos[6] = math.cos(yaw / 2), math.sin(yaw / 2)
        arms = p.n_act == 18  # a network that swings the arms (env.ARM_IDX, ARM_POSE)
        pose = M.POSE.copy()
        if arms:
            pose[ARM_IDX] = ARM_POSE
        d.qpos[r.qpos] = pose
        d.ctrl[r.act] = pose
        mujoco.mj_forward(m, d)
        p.reset()
        swing = []
        target = np.clip(np.array(cmd, dtype=float), CMD_MIN, CMD_MAX)
        ramp = np.zeros(3)
        bias = np.zeros(3)
        filt = None
        dt = M.CONTROL_DT
        if max_time is None:
            max_time = 4.0 + self.crs.x_end / max(abs(target[0]), 0.1) * 1.6
        e_mot = e_cu = 0.0
        t_steps = 0
        fell = False
        speeds = []
        torso = m.body("torso_link").id
        v0 = d.qvel[r.qvel].copy()
        k = 0
        x_start = d.qpos[0]
        while k * dt < max_time:
            R = d.xmat[1].reshape(3, 3)
            w = d.qvel[3:6]
            heading = math.atan2(R[1, 0], R[0, 0])
            ch, sh = math.cos(heading), math.sin(heading)
            vw = d.qvel[0:3]
            meas = np.array([ch * vw[0] + sh * vw[1], -sh * vw[0] + ch * vw[1], R[2] @ w])
            ramp += np.clip(target - ramp, -ACCEL * dt, ACCEL * dt)
            filt = meas.copy() if filt is None else filt + min(1.0, dt / TAU) * (meas - filt)
            e = np.clip(ramp - filt, -ERR_CLIP, ERR_CLIP)
            bias = np.clip(bias + KI * e * dt, -CLAMP, CLAMP)
            fed = np.clip(ramp + bias, CMD_MIN - CLAMP, CMD_MAX + CLAMP)
            t = (k + 1) * dt
            ph = 2 * math.pi * (math.fmod(t, PERIOD) / PERIOD)
            q = d.qpos[r.qpos]
            dq = d.qvel[r.qvel]
            x = np.concatenate([w * 0.25, -R[2], fed * np.array([2.0, 2.0, 0.25]),
                                q[:12] - pose[:12], dq[:12] * 0.05, p.last[:12],
                                [math.sin(ph), math.cos(ph)]]
                               + ([q[ARM_IDX] - pose[ARM_IDX], dq[ARM_IDX] * 0.05, p.last[12:]]
                                  if arms else []))
            a = p.act(x)
            tg = pose.copy()
            tg[:12] = pose[:12] + 0.25 * a[:12]
            if arms:
                tg[ARM_IDX] = pose[ARM_IDX] + 0.25 * a[12:]
            d.ctrl[r.act] = tg
            # Each shoulder's pitch and its own hip's, to see the arms swing against the legs.
            swing.append([q[ARM_IDX[0]], q[0], q[ARM_IDX[3]], q[6]])
            for _ in range(M.DECIMATION):
                mujoco.mj_step(m, d)
                v1 = d.qvel[r.qvel].copy()
                tau = d.actuator_force[r.act]
                e_mot += M.TIMESTEP * np.maximum(0.0, tau * 0.5 * (v0 + v1)).sum()
                e_cu += M.TIMESTEP * (COPPER * tau * tau).sum()
                v0 = v1
                t_steps += 1
            k += 1
            speeds.append(meas)
            px, py, pz = d.qpos[0:3]
            g_here = float(self.crs.grid.height(px, py))
            up_z = 1.0 - 2.0 * (d.xquat[torso][1] ** 2 + d.xquat[torso][2] ** 2)
            if pz - g_here < 0.5 or up_z < 0.5 or not np.isfinite(d.qpos).all():
                fell = True
                break
            if px >= self.crs.x_end:
                break
        T = t_steps * M.TIMESTEP
        dist = float(d.qpos[0] - x_start)
        e_idle = IDLE * T
        E = e_mot + e_cu + e_idle
        sp = np.array(speeds)
        sw = np.array(swing[len(swing) // 4:])
        arm = None
        if len(sw) > 10:
            arm = {}
            for side, (a_i, h_i) in (("left", (0, 1)), ("right", (2, 3))):
                c = np.corrcoef(sw[:, a_i], sw[:, h_i])[0, 1] if sw[:, a_i].std() > 1e-9 else 0.0
                arm[side] = dict(swing=float(sw[:, a_i].std()), against_hip=float(c))
        return dict(arms=arm, course=self.crs.name, cmd=[float(c) for c in cmd], fell=bool(fell),
                    crossed=bool((not fell) and d.qpos[0] >= self.crs.x_end), time=T,
                    distance=dist,
                    speed=dist / T if T > 0 else 0.0,
                    track_rms=float(np.sqrt(((sp[len(sp) // 4:, 0] - target[0]) ** 2).mean()))
                    if len(sp) > 4 else None,
                    energy=dict(motors=e_mot, copper=e_cu, idle=e_idle, total=E),
                    power=E / T if T > 0 else 0.0,
                    cot=E / (self.mass * 9.81 * dist) if dist > 0.1 else None)


SUITE = [("flat", 0.0), ("bumps", 0.02), ("bumps", 0.04), ("bumps", 0.06), ("waves", 0.1),
         ("hill", 10.0), ("valley", 10.0), ("hill", 15.0), ("steps", 0.05), ("steps", 0.08),
         ("blocks", 0.06)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--res", type=float, nargs="+", default=[0.25])
    ap.add_argument("--speed", type=float, nargs="+", default=[0.6, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--suite", nargs="*", help="feature:size items, e.g. bumps:0.04")
    ap.add_argument("--menagerie")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    men = M.find_menagerie(args.menagerie)
    suite = SUITE if not args.suite else [(s.split(":")[0], float(s.split(":")[1]))
                                          for s in args.suite]
    results = []
    for path in args.policy:
        pol = Policy(path)
        for res in args.res:
            for feat, size in suite:
                n_ok = 0
                n = 0
                for seed in range(args.seeds if feat in ("bumps", "blocks") else 1):
                    crs = course(feat, size, res, seed=seed)
                    run = Runner(men, crs, pol)
                    for sp in args.speed:
                        for y in ((0.0, 0.7) if feat not in ("bumps", "blocks") else (0.0,)):
                            t0 = time.time()
                            out = run.run((sp, 0.0, 0.0), y=y)
                            out.update(policy=Path(path).name, res=res, seed=seed, y=y)
                            results.append(out)
                            n += 1
                            n_ok += out["crossed"]
                last = [r for r in results[-n:] if r["cot"] is not None]
                cot = f", CoT {np.mean([r['cot'] for r in last]):.2f}" if last else ""
                arm = ""
                if pol.n_act == 18 and results[-1]["arms"]:
                    a = results[-1]["arms"]
                    arm = (f", arm swing {a['left']['swing']:.3f}/{a['right']['swing']:.3f} rad "
                           f"against hip {a['left']['against_hip']:+.2f}/"
                           f"{a['right']['against_hip']:+.2f}")
                print(f"{Path(path).name} res {res} {feat}({size:g}): {n_ok}/{n} crossed{cot}{arm}",
                      flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
    # Energy on flat ground, steady walking.
    return results


if __name__ == "__main__":
    main()
