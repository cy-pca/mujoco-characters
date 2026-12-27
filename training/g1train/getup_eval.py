"""Knock the G1 over and let a get-up network stand it up again, on CPU MuJoCo, as libcvc's
G1Walker.GetsUpAfterAFall does.

From standing still at the stand pose (held by the walking servos), a 60 N s shove on the torso
(over 0.1 s) from each of 8 directions. Once it has fallen (the pelvis under 0.5 m, or the torso
tilted past 60 degrees) the network drives its 23 joints; it is up once the pelvis is over 0.70 m,
the torso upright (its z axis's z over 0.9) and the pelvis under 0.3 m/s for 0.5 s, within 15 s of
the fall. Each friction given sets every robot collision geom's against the floor, as training
draws it.

    python -m g1train.getup_eval --policy runs/getup-v1/policy_N.npz [--friction 1.0 0.3 0.1]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from . import model as M
from .evaluate import Policy

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
GETUP_IDX = [M.G1_JOINTS.index(j) for j in
             M.LEG_JOINTS + M.WAIST_JOINTS + [f"{s}_{j}_joint" for s in ("left", "right")
                                               for j in ARM]]
SCALE = 0.5
STAND_H, STAND_UP, STAND_SPEED, SETTLE = 0.70, 0.9, 0.3, 0.5
FALL_H, FALL_UP = 0.5, 0.5


def trial(m, d, r, pol, angle, impulse=60.0, duration=0.1, limit=15.0):
    """One shove at ANGLE (rad, world): when it fell, when it was up (s), and the joules its
    motors did getting up (positive work)."""
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.7842 + 0.003  # env.STAND_HEIGHT: the pelvis standing at the stand pose
    d.qpos[r.qpos] = M.POSE
    d.ctrl[r.act] = M.POSE
    mujoco.mj_forward(m, d)
    torso = m.body("torso_link").id
    dt = M.CONTROL_DT
    pose = M.POSE[GETUP_IDX]
    t = 0.0
    fell_at = up_at = None
    risen = 0.0
    work = 0.0
    k = 0
    while t < 60.0:
        if fell_at is None:
            # Standing, then the shove.
            shove = 0.2 <= t < 0.2 + duration
            d.xfrc_applied[torso, :3] = ((impulse / duration) * math.cos(angle),
                                         (impulse / duration) * math.sin(angle), 0.0) \
                if shove else (0.0, 0.0, 0.0)
            tq = d.xquat[torso]
            if t > 0.2 and (d.qpos[2] < FALL_H or 1 - 2 * (tq[1] ** 2 + tq[2] ** 2) < FALL_UP):
                fell_at = t
                d.xfrc_applied[torso] = 0.0
                q = d.qpos[r.qpos]
                pol.reset()
                pol.last = (q[GETUP_IDX] - pose) / SCALE
            elif t > 3.0:
                return dict(fell=False)
        if fell_at is not None:
            R = d.xmat[1].reshape(3, 3)
            q, dq = d.qpos[r.qpos], d.qvel[r.qvel]
            x = np.concatenate([d.qvel[3:6] * 0.25, -R[2], q[GETUP_IDX] - pose,
                                dq[GETUP_IDX] * 0.05, pol.last])
            a = pol.act(x)
            tg = M.POSE.copy()
            tg[GETUP_IDX] = pose + SCALE * a
            d.ctrl[r.act] = tg
        v0 = d.qvel[r.qvel].copy()
        for _ in range(M.DECIMATION):
            mujoco.mj_step(m, d)
            if fell_at is not None:
                v1 = d.qvel[r.qvel]
                work += M.TIMESTEP * np.maximum(0.0, d.actuator_force[r.act] * 0.5 * (v0 + v1)).sum()
                v0 = v1.copy()
        k += 1
        t = k * dt
        if fell_at is not None:
            tq = d.xquat[torso]
            up = (d.qpos[2] > STAND_H and 1 - 2 * (tq[1] ** 2 + tq[2] ** 2) > STAND_UP
                  and np.linalg.norm(d.qvel[0:3]) < STAND_SPEED)
            risen = risen + dt if up else 0.0
            if risen >= SETTLE:
                up_at = t
                break
            if t - fell_at > limit or not np.isfinite(d.qpos).all():
                break
    return dict(fell=fell_at is not None, fell_at=fell_at, up_at=up_at,
                time=None if up_at is None else up_at - fell_at, work=work)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--friction", type=float, nargs="+", default=[1.0, 0.3, 0.1])
    ap.add_argument("--directions", type=int, default=8)
    ap.add_argument("--menagerie")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = M.build(M.find_menagerie(a.menagerie), None, sensors=False)
    m = r.model
    col = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0
           and (m.geom_contype[g] or m.geom_conaffinity[g])]
    m.geom_priority[col] = 1
    d = mujoco.MjData(m)
    results = []
    for path in a.policy:
        pol = Policy(path)
        for mu in a.friction:
            m.geom_friction[col, 0] = mu
            runs = [trial(m, d, r, pol, 2 * math.pi * i / a.directions)
                    for i in range(a.directions)]
            for i, x in enumerate(runs):
                x.update(policy=Path(path).name, friction=mu, direction=i)
            results += runs
            fell = [x for x in runs if x["fell"]]
            ups = [x for x in fell if x["up_at"] is not None]
            t = f", {np.mean([x['time'] for x in ups]):.1f} s on average" if ups else ""
            w = f", {np.mean([x['work'] for x in ups]):.0f} J of motor work" if ups else ""
            print(f"{Path(path).name} friction {mu:g}: up after {len(ups)} of {len(fell)} falls"
                  f" ({len(runs) - len(fell)} did not fall){t}{w}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))
    return results


if __name__ == "__main__":
    main()
