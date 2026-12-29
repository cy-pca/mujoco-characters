"""The three shipped runs' picked checkpoints as the cvcpkg data package
mujoco-characters-g1-checkpoints.

    # Copy them from the run folders into an install tree, checking each against its sha256:
    python -m g1train.checkpoints stage --runs runs --prefix stage
    # Pack that tree against the recipe (it builds nothing: the tree is the package):
    cvcpkg pack recipes/mujoco-characters-g1-checkpoints --from-prefix stage --platform any \\
        --local --output-dir dist
    # Check a staged or installed copy: every file's sha256, and that each checkpoint's actor is
    # the network mjchar ships (needs torch):
    python -m g1train.checkpoints verify <prefix>

The checkpoints are what `--resume` takes (`train.py`): the actor, the critic and the optimizer's
state, the last iteration, and the walking curriculum's levels or the get-up crane's share. They
are not in the repository. Each run's settings, evaluations, restarts and reward changes are, in
training/runs/<run>/; the package carries a copy of them beside each checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "mujoco-characters-g1-checkpoints"
RECIPE = ROOT / "recipes" / PACKAGE
POLICIES = ROOT / "src" / "mjchar" / "policies"
RUNS = ROOT / "training" / "runs"
# training/runs/<run>/ files shipped beside each checkpoint (the curves and log.csv are not).
RUN_FILES = ("config.json", "config-resume-*.json", "picks.csv", "restarts.jsonl",
             "changes.jsonl")
SUMS = "SHA256SUMS"


@dataclass(frozen=True)
class Pick:
    run: str
    iteration: int
    name: str  # src/mjchar/policies/g1_<name>.npz, exported from this checkpoint's actor
    sha256: str

    @property
    def path(self) -> str:
        return f"{self.run}/ckpt_{self.iteration}.pt"


PICKS = (
    Pick("rough-v1", 1200, "rough",
         "35f036e72d660653e5e40683e5c37f358f1dac8d49b452fa55d7925ff20af8a8"),
    Pick("arms-v1", 350, "arms",
         "53beda5e6d56b0868fa4354e173b07d8c993ac686ceb2e67c186bbf3b57f2a90"),
    Pick("getup-v1", 1700, "getup",
         "5cbc629f105cd24cb18ffad5994fe0212755af8718898c2ce3db84c5146071ea"),
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def share_dir(prefix: Path) -> Path:
    """The package's folder in PREFIX, or PREFIX itself when it is that folder."""
    prefix = Path(prefix)
    return prefix if (prefix / SUMS).is_file() else prefix / "share" / PACKAGE


def stage(runs: Path, prefix: Path, picks=PICKS, run_info: Path = RUNS) -> Path:
    """Copy each pick's checkpoint from RUNS/<run>/ into PREFIX/share/<package>/<run>/, refusing
    one whose sha256 is not the pinned one, with the repository's copy of its run's settings and
    evaluations, the package's README and licences, and a SHA256SUMS over all of it."""
    runs, out = Path(runs), Path(prefix) / "share" / PACKAGE
    for p in picks:
        got = sha256(runs / p.path)
        if got != p.sha256:
            raise SystemExit(f"{runs / p.path}: sha256 {got}, expected {p.sha256}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in picks:
        d = out / p.run
        d.mkdir()
        shutil.copyfile(runs / p.path, out / p.path)
        for pattern in RUN_FILES:
            for f in sorted((run_info / p.run).glob(pattern)):
                shutil.copyfile(f, d / f.name)
    shutil.copyfile(RECIPE / "README.md", out / "README.md")
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    shutil.copyfile(POLICIES / "LICENSE.unitree_rl_gym", out / "LICENSE.unitree_rl_gym")
    files = sorted(f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file())
    # sha256sum's format, so `sha256sum -c SHA256SUMS` checks it in the folder too.
    (out / SUMS).write_text("".join(f"{sha256(out / f)}  {f}\n" for f in files),
                            encoding="ascii", newline="\n")
    return out


def check_sums(d: Path, picks=PICKS) -> list[str]:
    """Problems with folder D's files against its SHA256SUMS and the pinned checkpoints."""
    bad = []
    listed = {}
    for line in (d / SUMS).read_text(encoding="ascii").splitlines():
        h, f = line.split("  ", 1)
        listed[f] = h
    have = {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()} - {SUMS}
    bad += [f"{f}: not in {SUMS}" for f in sorted(have - set(listed))]
    bad += [f"{f}: missing" for f in sorted(set(listed) - have)]
    bad += [f"{f}: sha256 differs from {SUMS}" for f in sorted(have & set(listed))
            if sha256(d / f) != listed[f]]
    bad += [f"{p.path}: sha256 is not the pinned {p.sha256}" for p in picks
            if listed.get(p.path) != p.sha256]
    return bad


def actor_arrays(actor) -> dict:
    """A checkpoint's actor state as mjchar's .npz arrays (as ppo.Actor.export_npz writes them)."""
    f = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return {"lstm.wi": f(actor["lstm.weight_ih_l0"].T), "lstm.wh": f(actor["lstm.weight_hh_l0"].T),
            "lstm.b": f(actor["lstm.bias_ih_l0"] + actor["lstm.bias_hh_l0"]),
            "layer0.w": f(actor["mlp.0.weight"].T), "layer0.b": f(actor["mlp.0.bias"]),
            "layer1.w": f(actor["mlp.2.weight"].T), "layer1.b": f(actor["mlp.2.bias"])}


def check_actors(d: Path, picks=PICKS, policies: Path = POLICIES) -> list[str]:
    """Problems with each checkpoint in D: it must load without unpickling code, be the iteration
    it is named for, and hold the actor that src/mjchar/policies/g1_<name>.npz was exported from."""
    import torch

    bad = []
    for p in picks:
        s = torch.load(d / p.path, map_location="cpu", weights_only=True)
        if s["iteration"] + 1 != p.iteration:
            bad.append(f"{p.path}: iteration {s['iteration'] + 1}")
        got = actor_arrays(s["ppo"]["actor"])
        with np.load(policies / f"g1_{p.name}.npz", allow_pickle=False) as z:
            if set(z.files) != set(got):
                bad.append(f"{p.path}: g1_{p.name}.npz holds {sorted(z.files)}")
            bad += [f"{p.path}: {k} differs from g1_{p.name}.npz" for k in sorted(got)
                    if k in z.files and not np.array_equal(got[k], z[k])]
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage", help="copy the picks into an install tree")
    s.add_argument("--runs", type=Path, required=True, help="the folder of the run folders")
    s.add_argument("--prefix", type=Path, required=True, help="the install tree to write")
    v = sub.add_parser("verify", help="check a staged or installed copy")
    v.add_argument("prefix", type=Path, help="a prefix, or its share/" + PACKAGE + " folder")
    v.add_argument("--sums-only", action="store_true", help="only the sha256s (no torch)")
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        out = stage(a.runs, a.prefix)
        print(f"staged {len(list(out.rglob('*')))} entries in {out}")
        for p in PICKS:
            print(f"  {p.path}  {p.sha256}")
        return
    d = share_dir(a.prefix)
    bad = check_sums(d) + ([] if a.sums_only else check_actors(d))
    for b in bad:
        print(b)
    if bad:
        raise SystemExit(f"{d}: {len(bad)} problem(s)")
    print(f"{d}: every sha256 matches" + ("" if a.sums_only else
          "; each checkpoint's actor is the network mjchar ships"))


if __name__ == "__main__":
    main()
