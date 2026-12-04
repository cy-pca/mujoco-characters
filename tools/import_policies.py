"""Convert upstream G1 walking checkpoints to the plain .npz files mjchar ships.

mjchar evaluates the policies with numpy alone, so it needs neither torch nor
onnxruntime. This script reads each upstream file without those packages too:
a small protobuf reader for ONNX and a restricted unpickler for TorchScript
archives (it maps only tensor storage and refuses every other class).

Fetch the upstream files at the pinned commits (see src/mjchar/policies/README.md)
into one folder, then:

    python tools/import_policies.py <folder> [--menagerie <share/mujoco-menagerie>]

<folder> must hold:
    unitree_rl_gym/deploy/pre_train/g1/motion.pt
    unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx
    mujoco_playground/rss2025/mujoco_playground/experimental/sim2sim/onnx/g1_policy.onnx
    mujoco_playground/rss2025/mujoco_playground/_src/locomotion/g1/xmls/*.xml

Output: src/mjchar/policies/g1_{rlgym,rllab,playground}.npz (float32 arrays only,
loadable with numpy.load(allow_pickle=False)).
"""

from __future__ import annotations

import argparse
import collections
import glob
import io
import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "mjchar" / "policies"

# --------------------------------------------------------------------------- ONNX


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def _fields(b):
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        elif w == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"protobuf wire type {w}")
        yield f, w, v


def _packed(v, w):
    if w != 2:
        return [v]
    out, j = [], 0
    while j < len(v):
        d, j = _varint(v, j)
        out.append(d)
    return out


def _tensor(b):
    dims, dt, name, raw, fdata = [], 1, "", None, []
    for f, w, v in _fields(b):
        if f == 1:
            dims += _packed(v, w)
        elif f == 2:
            dt = v
        elif f == 8:
            name = bytes(v).decode()
        elif f == 9:
            raw = bytes(v)
        elif f == 4:
            fdata.append(np.frombuffer(bytes(v), np.float32))
    if dt != 1:
        raise ValueError(f"{name}: only float32 initializers are supported (dtype {dt})")
    a = np.frombuffer(raw, np.float32).copy() if raw is not None else np.concatenate(fdata)
    return name, a.reshape(dims)


def _node(b):
    ins, outs, op, attrs = [], [], "", {}
    for f, w, v in _fields(b):
        if f == 1:
            ins.append(bytes(v).decode())
        elif f == 2:
            outs.append(bytes(v).decode())
        elif f == 4:
            op = bytes(v).decode()
        elif f == 5:
            name, val = None, None
            for g, ww, vv in _fields(v):
                if g == 1:
                    name = bytes(vv).decode()
                elif g == 3:
                    val = vv
                elif g == 2:
                    val = float(np.frombuffer(bytes(vv), np.float32)[0])
            attrs[name] = val
    return {"op": op, "inputs": ins, "outputs": outs, "attrs": attrs}


def load_onnx(path):
    """(nodes, initializers) of an ONNX model's main graph."""
    data = Path(path).read_bytes()
    graph = next(v for f, _, v in _fields(data) if f == 7)
    nodes, inits = [], {}
    for f, _, v in _fields(graph):
        if f == 1:
            nodes.append(_node(v))
        elif f == 5:
            k, a = _tensor(v)
            inits[k] = a
    return nodes, inits


def gemm_layers(nodes, inits):
    """[(W as in x out, b)] for each Gemm node in graph order."""
    layers = []
    for n in nodes:
        if n["op"] != "Gemm":
            continue
        W, b = inits[n["inputs"][1]], inits[n["inputs"][2]]
        if n["attrs"].get("transB", 0):
            W = W.T
        layers.append((np.ascontiguousarray(W, np.float32), b.astype(np.float32)))
    return layers


# --------------------------------------------------------------------------- TorchScript


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {"state": st})


_STORAGE = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}


def _rebuild_tensor(storage, offset, size, stride, *rest):
    if not size:
        return storage[offset:offset + 1].reshape(())
    it = storage.itemsize
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=size, strides=[s * it for s in stride]).copy()


def load_torchscript(path):
    """{dotted.name: ndarray} for every tensor attribute of a TorchScript module."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return _rebuild_tensor
            if mod == "torch" and name in _STORAGE:
                return name
            if (mod, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if mod == "torch.jit._pickle":
                return (lambda v, tag: v) if name == "restore_type_tag" else (lambda v: v)
            if mod.startswith("__torch__."):
                return type(name, (_Stub,), {})
            raise pickle.UnpicklingError(f"refusing to load {mod}.{name}")

        def persistent_load(self, pid):
            _, kind, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), _STORAGE[kind]).copy()

    obj = Unpickler(io.BytesIO(z.read(f"{root}/data.pkl"))).load()
    out = {}

    def walk(o, prefix):
        for k, v in vars(o).items():
            if isinstance(v, np.ndarray):
                out[prefix + k] = v
            elif isinstance(v, _Stub):
                walk(v, prefix + k + ".")

    walk(obj, "")
    return out


# --------------------------------------------------------------------------- converters


def convert_rlgym(src: Path) -> dict:
    t = load_torchscript(src / "unitree_rl_gym/deploy/pre_train/g1/motion.pt")
    return {
        "lstm.wi": t["memory.weight_ih_l0"].T,  # in x 4h, gates i f g o
        "lstm.wh": t["memory.weight_hh_l0"].T,
        "lstm.b": t["memory.bias_ih_l0"] + t["memory.bias_hh_l0"],
        "layer0.w": t["actor.0.weight"].T,
        "layer0.b": t["actor.0.bias"],
        "layer1.w": t["actor.2.weight"].T,
        "layer1.b": t["actor.2.bias"],
    }


def convert_rllab(src: Path) -> dict:
    nodes, inits = load_onnx(src / "unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx")
    ops = [n["op"] for n in nodes]
    assert ops == ["Gemm", "Elu"] * 3 + ["Gemm"], ops
    out = {}
    for i, (W, b) in enumerate(gemm_layers(nodes, inits)):
        out[f"layer{i}.w"], out[f"layer{i}.b"] = W, b
    return out


G1_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
G1_JOINTS += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
G1_JOINTS += [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]


def convert_playground(src: Path, menagerie: Path) -> dict:
    base = src / "mujoco_playground/rss2025/mujoco_playground"
    nodes, inits = load_onnx(base / "experimental/sim2sim/onnx/g1_policy.onnx")
    ops = [n["op"] for n in nodes]
    assert ops[:2] == ["Sub", "Mul"] and ops[-2:] == ["Split", "Tanh"], ops
    out = {"obs_mean": inits[nodes[0]["inputs"][1]], "obs_rstd": inits[nodes[1]["inputs"][1]]}
    for i, (W, b) in enumerate(gemm_layers(nodes, inits)):
        out[f"layer{i}.w"], out[f"layer{i}.b"] = W, b

    # The actuator and joint parameters of the model it was trained on, by joint name
    # (Menagerie G1 joint order), so mjchar can give a Menagerie G1 the same servos.
    import mujoco

    xmls = base / "_src/locomotion/g1/xmls"
    assets = {os.path.basename(p): Path(p).read_bytes() for p in glob.glob(str(xmls / "*.xml"))}
    for p in glob.glob(str(menagerie / "unitree_g1" / "assets" / "*")):
        assets[os.path.basename(p)] = Path(p).read_bytes()
    m = mujoco.MjModel.from_xml_path(str(xmls / "scene_mjx_feetonly_flat_terrain.xml"), assets)
    kp, kd, damping, armature, frictionloss, pose = [], [], [], [], [], []
    key = m.keyframe("knees_bent")
    for jn in G1_JOINTS:
        j = m.joint(jn).id
        a = next(i for i in range(m.nu) if m.actuator_trnid[i, 0] == j)
        kp.append(m.actuator_gainprm[a, 0])
        kd.append(-m.actuator_biasprm[a, 2])
        dof = m.jnt_dofadr[j]
        damping.append(m.dof_damping[dof])
        armature.append(m.dof_armature[dof])
        frictionloss.append(m.dof_frictionloss[dof])
        pose.append(key.qpos[m.jnt_qposadr[j]])
    for k, v in (("kp", kp), ("kd", kd), ("damping", damping), ("armature", armature),
                 ("frictionloss", frictionloss), ("default_pose", pose)):
        out[k] = np.array(v, np.float32)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="folder with the upstream checkouts (see above)")
    ap.add_argument("--menagerie", type=Path, help="share/mujoco-menagerie (default: from the prefix)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent / "src"))
    from mjchar.robots import menagerie_root

    men = menagerie_root(a.menagerie)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, arrays in (("g1_rlgym", convert_rlgym(a.src)), ("g1_rllab", convert_rllab(a.src)),
                         ("g1_playground", convert_playground(a.src, men))):
        arrays = {k: np.ascontiguousarray(v, np.float32) for k, v in arrays.items()}
        path = a.out / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        print(f"wrote {path} ({path.stat().st_size} bytes): " + ", ".join(f"{k}{list(v.shape)}" for k, v in arrays.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
