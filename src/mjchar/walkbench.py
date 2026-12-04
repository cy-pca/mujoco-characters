"""Measure a G1 walking policy: velocity tracking, falls under random commands, pushes.

    mjchar walk --bench out/bench.json [--policy g1-rlgym] [--minutes 10]

Three measurements, all headless and seeded:

tracking
    For a grid of commands, walk 10 s and average the measured heading-frame
    velocity over the last 6 s.
random
    Random commands for N minutes: each held 1-5 s, drawn uniformly from the
    command box (15 % of them zero). Counts falls (the robot is stood up again
    where it fell) and reports the RMS tracking error over the second half of
    each command's hold (per command, from the mean velocity over that half).
push
    Walk 3 s at a command, push, walk 4 s more; eight directions per size.
    "kick" adds a horizontal velocity to the pelvis, as the policies' training
    pushes did; "torso" pushes the torso's centre of mass with a force for 0.1 s
    (a harder test: it also tips the robot). Reports the largest size survived
    from every direction.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np

from . import locomotion as L

GRID = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, -0.3, 0.0),
        (0.0, 0.0, 0.5), (0.0, 0.0, -0.5), (0.0, 0.0, 1.0), (0.5, 0.0, 0.5), (0.8, 0.2, -0.4)]
IMPULSES = [10, 20, 30, 40, 50, 60, 80]  # N s on the torso, over 0.1 s
KICKS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]  # m/s added to the pelvis


def default_scene() -> Path:
    from .robots import menagerie_root

    return menagerie_root() / "unitree_g1" / "scene.xml"


def _scene_name(scene) -> str:
    """The scene relative to Menagerie when it is one of Menagerie's (no local paths in reports)."""
    from .robots import menagerie_root

    p = Path(scene).resolve()
    try:
        return "mujoco-menagerie/" + p.relative_to(menagerie_root().resolve()).as_posix()
    except (ValueError, FileNotFoundError):
        return p.name


def _walker(scene: Path, policy: str, correct: bool):
    m = mujoco.MjModel.from_xml_path(str(scene))
    w = L.Walker(m, policy, correct=correct)
    return m, w, mujoco.MjData(m)


def tracking(scene, policy, correct, seconds=10.0, settle=4.0, grid=GRID):
    _, w, d = _walker(scene, policy, correct)
    rows = []
    for c in grid:
        w.reset(d)
        w.set_command(*c)
        got, fell = [], None
        for k in range(int(seconds / w.policy.ctrl_dt)):
            w.step(d)
            if (k + 1) * w.policy.ctrl_dt > settle:
                got.append(w.measured(d))
            if w.fallen(d):
                fell = round((k + 1) * w.policy.ctrl_dt, 2)
                break
        mean = np.mean(got, 0) if got else np.full(3, np.nan)
        rows.append({"command": list(c), "target": w.target.round(3).tolist(), "measured": mean.round(3).tolist(),
                     "error": (mean - w.target).round(3).tolist(), "fell_at": fell})
    return rows


def random_commands(scene, policy, correct, minutes=10.0, seed=0, hold=(1.0, 5.0), p_zero=0.15):
    _, w, d = _walker(scene, policy, correct)
    rng = np.random.default_rng(seed)
    r = w.policy.ranges
    w.reset(d)
    dt = w.policy.ctrl_dt
    n = int(minutes * 60 / dt)
    falls, seg_err, inst_err, cur = [], [], [], []
    t_next, t_seg0, seg_len, fell_in_seg = 0.0, 0.0, 0.0, False
    dist = 0.0
    prev = d.qpos[w.root_q:w.root_q + 2].copy()
    for k in range(n):
        t = k * dt
        if t >= t_next:
            if cur and not fell_in_seg:  # the previous hold's second half, averaged
                seg_err.append(np.mean(cur, 0) - w.target)
            c = np.zeros(3) if rng.random() < p_zero else rng.uniform(r[:, 0], r[:, 1])
            w.set_command(*c)
            seg_len = rng.uniform(*hold)
            t_seg0, t_next, cur, fell_in_seg = t, t + seg_len, [], False
        w.step(d)
        if t - t_seg0 > seg_len / 2:
            mv = w.measured(d)
            cur.append(mv)
            inst_err.append(mv - w.target)
        if w.fallen(d):
            falls.append(round(t, 2))
            fell_in_seg = True
            xy = d.qpos[w.root_q:w.root_q + 2].copy()
            heading = w.heading(d)
            target = w.target.copy()
            w.reset(d, xy, heading)
            w.target[:] = target
            prev = xy
            continue
        xy = d.qpos[w.root_q:w.root_q + 2]
        dist += float(np.hypot(*(xy - prev)))
        prev = xy.copy()
    e, ie = np.array(seg_err), np.array(inst_err)
    return {"minutes": minutes, "seed": seed, "commands": len(seg_err), "falls": len(falls),
            "falls_per_minute": round(len(falls) / minutes, 3), "fall_times_s": falls,
            # per command: mean velocity over the second half of its hold minus the command
            "rms_error": np.sqrt((e ** 2).mean(0)).round(3).tolist(),
            "mean_abs_error": np.abs(e).mean(0).round(3).tolist(),
            # instantaneous pelvis velocity, so it includes the gait's own sway and yaw wobble
            "rms_error_instantaneous": np.sqrt((ie ** 2).mean(0)).round(3).tolist(),
            "distance_m": round(dist, 1)}


def push(scene, policy, correct, command=(0.0, 0.0, 0.0), kind="kick", sizes=None, directions=8, duration=0.1):
    """kind="kick": add a horizontal velocity (m/s) to the pelvis, as the policies' training pushes did.
    kind="torso": push the torso's centre of mass with a force for `duration` s; sizes in N s."""
    m, w, d = _walker(scene, policy, correct)
    dt = w.policy.ctrl_dt
    sizes = sizes or (KICKS if kind == "kick" else IMPULSES)
    survived = {}
    for J in sizes:
        ok = []
        for i in range(directions):
            a = 2 * np.pi * i / directions
            w.reset(d)
            w.set_command(*command)
            for _ in range(int(3.0 / dt)):
                w.step(d)
            h = w.heading(d)  # direction relative to the robot: 0 pushes it forward, 90 deg to its left
            u = np.array([np.cos(h + a), np.sin(h + a), 0.0])
            if kind == "kick":
                d.qvel[w.root_v:w.root_v + 3] += J * u
            else:
                d.xfrc_applied[w.torso, :3] = J / duration * u
                for _ in range(int(round(duration / dt))):
                    w.step(d)
                d.xfrc_applied[w.torso, :3] = 0.0
            fell = w.fallen(d)
            for _ in range(int(4.0 / dt)):
                if fell:
                    break
                w.step(d)
                fell = w.fallen(d)
            ok.append(not fell)
        survived[J] = ok
    mass = float(m.body_subtreemass[w.pelvis])
    clean = 0  # largest size up to which every size survived from every direction
    for J in sizes:
        if not all(survived[J]):
            break
        clean = J
    unit = "m/s" if kind == "kick" else "N s"
    return {"kind": kind, "unit": unit, "command": list(command), "robot_mass_kg": round(mass, 2),
            "directions": directions, "duration_s": None if kind == "kick" else duration,
            "survived": {str(J): v for J, v in survived.items()},
            "max_all_directions": clean, "any_direction": [J for J in sizes if any(survived[J])]}


def run(scene, policy, correct, minutes, out: Path | None, seed=0) -> dict:
    t0 = time.time()
    if correct is None:
        correct = L.make_policy(policy).correct
    res = {"policy": policy, "correct": correct, "scene": _scene_name(scene), "mujoco": mujoco.__version__}
    res["tracking"] = tracking(scene, policy, correct)
    print_tracking(res["tracking"])
    res["random"] = random_commands(scene, policy, correct, minutes, seed)
    rr = res["random"]
    print(f"random commands: {rr['minutes']} min, {rr['commands']} commands, {rr['falls']} falls "
          f"({rr['falls_per_minute']}/min), per-command RMS error vx/vy/wz {rr['rms_error']}, "
          f"instantaneous {rr['rms_error_instantaneous']}, {rr['distance_m']} m walked")
    res["push"] = [push(scene, policy, correct, c, kind) for kind in ("kick", "torso")
                   for c in ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0))]
    for p in res["push"]:
        print(f"{p['kind']} at command {p['command']}: survives {p['max_all_directions']} {p['unit']} from all "
              f"{p['directions']} directions; " + ", ".join(
                  f"{J}: {''.join('o' if x else 'x' for x in v)}" for J, v in p["survived"].items()))
    res["wall_seconds"] = round(time.time() - t0, 1)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    return res


def print_tracking(rows) -> None:
    print("command (vx, vy, wz)      target              measured            fell")
    for r in rows:
        print(f"{str(tuple(r['command'])):<25s} {str(tuple(r['target'])):<19s} {str(tuple(r['measured'])):<19s} {r['fell_at']}")
