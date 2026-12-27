"""Ship a trained network: a run's policy_<it>.npz as mjchar's src/mjchar/policies/g1_<name>.npz.

    python -m g1train.export g1train-runs/rough-v1/policy_900.npz --name rough

The bundled .npz holds the seven float32 arrays of g1_rlgym.npz's layout (an LSTM, Linear, ELU,
Linear, of any sizes) and nothing else (mjchar loads every array as float64, and its tests check
that each is float32), so the run and iteration it came from go in src/mjchar/policies/README.md
instead. Prints its sha256, which libcvc's tools/walk_policies/gen_g1_trained_weights.py checks
before it writes the C++ arrays.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

KEYS = ("lstm.wi", "lstm.wh", "lstm.b", "layer0.w", "layer0.b", "layer1.w", "layer1.b")


def shapes(n_in, units, hidden, n_out):
    return {"lstm.wi": (n_in, 4 * units), "lstm.wh": (units, 4 * units), "lstm.b": (4 * units,),
            "layer0.w": (units, hidden), "layer0.b": (hidden,), "layer1.w": (hidden, n_out),
            "layer1.b": (n_out,)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("policy", type=Path, help="a run's policy_<it>.npz")
    ap.add_argument("--name", required=True, help="g1_<name>.npz, mjchar's g1-<name>")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[2] / "src" / "mjchar" / "policies")
    a = ap.parse_args(argv)
    with np.load(a.policy, allow_pickle=False) as z:
        meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta.")}
        arrays = {k: np.ascontiguousarray(z[k], dtype=np.float32) for k in KEYS}
    n_in, units = arrays["lstm.wi"].shape[0], arrays["lstm.wh"].shape[0]
    hidden, n_out = arrays["layer1.w"].shape
    for k, shape in shapes(n_in, units, hidden, n_out).items():
        if arrays[k].shape != shape or not np.all(np.isfinite(arrays[k])):
            raise SystemExit(f"{a.policy}: {k} is {arrays[k].shape}, expected finite {shape}")
    out = a.out / f"g1_{a.name}.npz"
    np.savez(out, **arrays)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out}\n  from {a.policy} ({', '.join(f'{k} {v}' for k, v in meta.items())})"
          f"\n  sha256 {sha}")


if __name__ == "__main__":
    main()
