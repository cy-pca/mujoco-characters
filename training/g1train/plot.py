"""Plot a run's training curves (log.jsonl) as one PNG of small multiples.

    python -m g1train.plot g1train-runs/rough-v1 [--out curves.png] [--csv log.csv]

--csv also writes the plotted columns (and the iteration and wall time) as a small CSV, to keep
with the run's config.json where the full log.jsonl is too big to. A dashed line marks each
restart (restarts.jsonl: a resume from a checkpoint) and each change of settings
(changes.jsonl); --mark IT:LABEL marks others, such as the iteration shipped.

Needs matplotlib, which the training prefix does not have: run it with any Python that has
matplotlib and numpy (it imports nothing else from g1train).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SERIES = "#257de0"  # one series per panel: the first categorical slot
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

PANELS = {
    "walk": [("level", "terrain level (0 to 10)"), ("fell", "episodes ending in a fall"),
             ("track_err", "velocity error (m/s)"), ("ep_return", "episode return"),
             ("std", "exploration std"), ("fps", "control steps per second")],
    "getup": [("assist", "assist (share of m g)"), ("success", "fallen robots up at the end"),
              ("stood", "fallen robots that stood"), ("t_stand", "time to stand (s)"),
              ("ep_return", "episode return"), ("std", "exploration std")],
    "arms": [("level", "terrain level (0 to 10)"), ("fell", "episodes ending in a fall"),
             ("track_err", "velocity error (m/s)"), ("r_arm_swing", "arm swing reward (0 to 1)"),
             ("r_arm_pose", "arm pose reward (0 to 1)"), ("std", "exploration std")],
}


def smooth(y, k=15):
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() < k:
        return y
    c = np.convolve(np.where(ok, y, 0.0), np.ones(k), "same")
    n = np.convolve(ok.astype(float), np.ones(k), "same")
    return np.where(n > 0, c / np.maximum(n, 1), np.nan)


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--mark", nargs="*", default=[], help="IT:LABEL, e.g. 1200:shipped")
    a = ap.parse_args(argv)
    rows = [json.loads(line) for line in (a.run / "log.jsonl").read_text().splitlines() if line]
    cfg = json.loads((a.run / "config.json").read_text())
    task = cfg["args"].get("task", "walk")
    if task == "walk" and cfg["args"].get("arms"):
        task = "arms"
    it = np.array([r["it"] for r in rows])
    marks = {}  # iteration -> label; a change made at a restart is labelled a change
    for name, label in (("restarts.jsonl", "restart"), ("changes.jsonl", "change")):
        f = a.run / name
        if f.exists():
            for x in f.read_text().splitlines():
                if x:
                    marks[json.loads(x)["iteration"]] = label
    for m in a.mark:
        marks[int(m.split(":", 1)[0])] = m.split(":", 1)[1]
    marks = sorted(marks.items())
    # Worlds: config.json's, then each resume's (config-resume-*.json), in the order they ran.
    worlds = [cfg["args"]["envs"]]
    for f in sorted(a.run.glob("config-resume-*.json"), key=lambda f: f.stat().st_mtime):
        n = json.loads(f.read_text())["args"]["envs"]
        if n != worlds[-1]:
            worlds.append(n)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), dpi=120)
    for k, (ax, (key, label)) in enumerate(zip(axes.ravel(), PANELS[task])):
        y = np.array([r.get(key, np.nan) for r in rows], dtype=float)
        ax.plot(it, y, color=SERIES, lw=1.0, alpha=0.25)
        ax.plot(it, smooth(y), color=SERIES, lw=2.0)
        for i, (x, text) in enumerate(marks):
            ax.axvline(x, color=TEXT2, lw=0.8, ls="--", zorder=0)
            if k == 0:  # labels stepped down so that close marks don't collide
                ax.annotate(f" {text} {x}", (x, 1.0 - 0.07 * (i % 3)),
                            xycoords=("data", "axes fraction"), va="top", ha="left", fontsize=7,
                            color=TEXT2)
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.set_xlabel("iteration", fontsize=8, color=TEXT2)
    fig.suptitle(f"{a.run.name}: {len(rows)} iterations, {' then '.join(map(str, worlds))} "
                 f"worlds, {rows[-1]['time'] / 3600:.1f} h", x=0.01, ha="left", fontsize=11,
                 color=TEXT)
    fig.tight_layout()
    out = a.out or a.run / "curves.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")
    if a.csv:
        keys = ["it", "time"] + [k for k, _ in PANELS[task]]
        with open(a.csv, "w", newline="") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join("" if r.get(k) is None else f"{r[k]:.6g}" for k in keys) + "\n")
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    main()
