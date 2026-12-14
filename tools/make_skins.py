"""Regenerate skins/: the ready-made skins the package installs to share/mujoco-characters/skins/.

    <prefix>/python tools/make_skins.py            # rewrite skins/
    <prefix>/python tools/make_skins.py --check    # exit 1 if skins/ differs from a fresh build

Each skin is MuJoCo's SKN file for a character bound to the Unitree G1 (``mjchar skin``), plus
its base-colour texture. A program without MuJoCo can pose it on the G1's bodies (libcvc's
cvc::ariadne::pose_humanoid_skin draws an Ariadne humanoid@1 avatar with it).

Today there is one: ``g1_mannequin``, the synthetic test rig (src/mjchar/testrig.py, default
template and pose) bound to the G1. Everything in it is generated here; the bones' bind poses are
the G1's bodies from mujoco-menagerie (BSD-3-Clause, Unitree Robotics), whose licence ships beside
it as LICENSE.unitree_g1.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mjchar.mjcf import convert  # noqa: E402
from mjchar.robots import get_profile  # noqa: E402
from mjchar.testrig import make_test_rig  # noqa: E402

SKINS = ROOT / "skins"
NAME = "g1_mannequin"


def build(out: Path) -> list[Path]:
    """Write the skins into ``out``; return the files written."""
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mjchar-skins-") as tmp:
        tmp = Path(tmp)
        glb = tmp / "mannequin.glb"
        make_test_rig(glb)
        xml, _binding, _report = convert(glb, tmp / "g1", get_profile("g1"))
        skn = xml.with_suffix(".skn")
        png = xml.parent / "mannequin_basecolor.png"
        lic = xml.parent / "LICENSE.unitree_g1"
        files = [(skn, out / f"{NAME}.skn"), (png, out / f"{NAME}.png"), (lic, out / "LICENSE.unitree_g1")]
        for src, dst in files:
            shutil.copyfile(src, dst)
    return [dst for _src, dst in files]


def read_skn(path: Path) -> dict:
    """An SKN file's arrays: vertices, texcoords, faces and per bone its name, bind pose, vertex
    ids and weights. Raises on a short file or bytes after the last bone."""
    import numpy as np

    b = path.read_bytes()
    nv, nt, nf, nb = struct.unpack_from("<4i", b, 0)
    at = 16
    skin = {}
    for key, n, dt in (("vertices", 3 * nv, "<f4"), ("texcoords", 2 * nt, "<f4"), ("faces", 3 * nf, "<i4")):
        skin[key] = np.frombuffer(b, dt, n, at)
        at += 4 * n
    skin["bones"] = []
    for _ in range(nb):
        name = b[at : at + 40].split(b"\0")[0].decode()
        at += 40
        pose = np.frombuffer(b, "<f4", 7, at)
        at += 28
        (count,) = struct.unpack_from("<i", b, at)
        at += 4
        ids = np.frombuffer(b, "<i4", count, at)
        weights = np.frombuffer(b, "<f4", count, at + 4 * count)
        at += 8 * count
        skin["bones"].append((name, pose, ids, weights))
    if at != len(b):
        raise ValueError(f"{path}: {len(b) - at} bytes after the last bone")
    return skin


def same_skin(a: Path, b: Path, atol: float = 1e-5) -> bool:
    """The same mesh and binding: equal counts, faces, bone names and vertex ids, and floats within
    ``atol`` (a fresh build on another platform may round the last bits differently)."""
    import numpy as np

    x, y = read_skn(a), read_skn(b)
    if len(x["bones"]) != len(y["bones"]) or not np.array_equal(x["faces"], y["faces"]):
        return False
    for key in ("vertices", "texcoords"):
        if x[key].shape != y[key].shape or not np.allclose(x[key], y[key], atol=atol):
            return False
    for (n1, p1, i1, w1), (n2, p2, i2, w2) in zip(x["bones"], y["bones"]):
        if n1 != n2 or not np.array_equal(i1, i2):
            return False
        if not (np.allclose(p1, p2, atol=atol) and np.allclose(w1, w2, atol=atol)):
            return False
    return True


def same_image(a: Path, b: Path) -> bool:
    """The same pixels (PNG bytes depend on the zlib that wrote them)."""
    import numpy as np
    from PIL import Image

    with Image.open(a) as x, Image.open(b) as y:
        return x.size == y.size and np.array_equal(np.asarray(x.convert("RGBA")), np.asarray(y.convert("RGBA")))


def same_file(a: Path, b: Path) -> bool:
    if a.suffix == ".skn":
        return same_skin(a, b)
    if a.suffix == ".png":
        return same_image(a, b)
    # Text (the licence): a Windows checkout may have given it CRLF.
    return a.read_bytes().replace(b"\r\n", b"\n") == b.read_bytes().replace(b"\r\n", b"\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare a fresh build with skins/")
    args = ap.parse_args()
    if not args.check:
        for f in build(SKINS):
            print(f"wrote {f.relative_to(ROOT)} ({f.stat().st_size} bytes)")
        return 0
    with tempfile.TemporaryDirectory(prefix="mjchar-skins-check-") as tmp:
        fresh = build(Path(tmp))
        bad = [f.name for f in fresh if not (SKINS / f.name).is_file() or not same_file(SKINS / f.name, f)]
    if bad:
        print(f"skins/ is out of date ({', '.join(bad)}): run tools/make_skins.py", file=sys.stderr)
        return 1
    print("skins/ matches a fresh build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
