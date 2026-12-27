"""The G1 as libcvc builds it, for training.

libcvc's cvc::physics::g1_walker (src/cvc/physics/g1_walker.cpp, mujoco/mujoco_engine.cpp) takes
the Menagerie's unitree_g1/scene.xml and, before compiling it:

- replaces the geom ``floor`` with an hfield geom ``cvc_terrain`` holding the terrain's heights,
  with the floor's contact parameters (``add_terrain``);
- welds a 1.658858 kg battery body (no geoms) into ``torso_link`` (``g1_battery``), so the robot
  weighs 35 kg;
- sets the 2 ms step.

After compiling it rewrites every actuator as a position servo with the policy's gains (gain kp,
bias -kp q - kd qdot), keeps the Menagerie's force ranges (the motors' torque limits), leaves the
targets unclamped, and sets every joint's armature to 0.01 and its friction loss to 0. This module
does the same, and adds sensors the trainer reads (feet, contacts, actuator forces).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                        "wrist_roll", "wrist_pitch", "wrist_yaw")]
G1_JOINTS = LEG_JOINTS + WAIST_JOINTS + ARM_JOINTS  # libcvc's g1 order (the Menagerie's)
NJ = len(G1_JOINTS)  # 29
NLEG = 12

# unitree_rl_gym's G1 servos, as libcvc's walk_policy.cpp kServo has them.
_LEG_POSE = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0]
_LEG_KP = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0]
_LEG_KD = [2.0, 2.0, 2.0, 4.0, 2.0, 2.0]
POSE = np.array(_LEG_POSE * 2 + [0.0] * 17)
# The arm joints an arm-swinging walker drives (G1_JOINTS indices): left shoulder pitch, roll,
# elbow, then the right's; and their pose while walking: hanging, a little out from the body, the
# elbow 25 degrees from straight (1.57 is straight; the stand pose's 0 holds the forearm forward).
# libcvc's g1_walk_policy::arm_joints() and arm_pose().
ARM_IDX = [15, 16, 18, 22, 23, 25]
ARM_POSE = [0.0, 0.1, 1.15, 0.0, -0.1, 1.15]
KP = np.array(_LEG_KP * 2 + [200.0] * 3 + [40.0] * 14)
KD = np.array(_LEG_KD * 2 + [5.0] * 3 + [2.0] * 14)
ARMATURE = 0.01
FRICTIONLOSS = 0.0

TIMESTEP = 0.002  # s, g1_walk_policy::physics_step
DECIMATION = 10  # MuJoCo steps per 20 ms control period
CONTROL_DT = TIMESTEP * DECIMATION

# g1_battery(): the G1 is 35 kg with its battery, the Menagerie's bodies 33.341142 kg.
BATTERY_MASS = 35.0 - 33.341142
BATTERY_POS = (-0.03, 0.0, 0.15)
BATTERY_HALF = (0.03, 0.08, 0.06)

TERRAIN = "cvc_terrain"  # libcvc's name for the hfield and its geom
TERRAIN_BASE = 1.0  # m of solid below the lowest point (hfield size[3])
FLAT_RANGE = 1e-3  # a flat field's elevation range (hfield size[2])

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_SITES = ("left_foot", "right_foot")
# Bodies whose touching the ground ends an episode (a fall).
FALL_BODIES = ("pelvis", "torso_link", "left_knee_link", "right_knee_link",
               "left_hip_roll_link", "right_hip_roll_link")


def find_menagerie(prefix: str | Path | None = None) -> Path:
    """The Menagerie's unitree_g1 directory: under PREFIX (a cvcpkg prefix), else beside this
    Python's prefix, else $MUJOCO_MENAGERIE."""
    import os
    import sys
    cands = []
    if prefix:
        cands.append(Path(prefix))
    if os.environ.get("MUJOCO_MENAGERIE"):
        cands.append(Path(os.environ["MUJOCO_MENAGERIE"]))
    cands.append(Path(sys.prefix))
    for c in cands:
        for p in (c / "unitree_g1", c / "share" / "mujoco-menagerie" / "unitree_g1"):
            if (p / "scene.xml").is_file():
                return p
    raise FileNotFoundError("no Menagerie unitree_g1 found (cvcpkg install mujoco-menagerie, or "
                            "set MUJOCO_MENAGERIE)")


@dataclass
class Grid:
    """A height field as libcvc's mujoco_grid holds one: heights[row, col] at
    (x0 + col dx, y0 + row dy)."""

    heights: np.ndarray
    x0: float
    y0: float
    dx: float
    dy: float

    @property
    def rows(self) -> int:
        return self.heights.shape[0]

    @property
    def cols(self) -> int:
        return self.heights.shape[1]

    def height(self, x, y):
        """The surface MuJoCo collides with under (x, y): each cell split into two triangles
        along its diagonal, as MuJoCo's hfield is (vectorized; clamped to the grid)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        u = np.clip((x - self.x0) / self.dx, 0.0, self.cols - 1 - 1e-9)
        v = np.clip((y - self.y0) / self.dy, 0.0, self.rows - 1 - 1e-9)
        c = np.floor(u).astype(np.int64)
        r = np.floor(v).astype(np.int64)
        fu = u - c
        fv = v - r
        h = self.heights
        h00 = h[r, c]
        h10 = h[r, c + 1]
        h01 = h[r + 1, c]
        h11 = h[r + 1, c + 1]
        # MuJoCo's hfield triangles: (00, 11, 10) below the diagonal fu > fv, (00, 01, 11) above.
        lower = fu >= fv
        z_lower = h00 + fu * (h10 - h00) + fv * (h11 - h10)
        z_upper = h00 + fv * (h01 - h00) + fu * (h11 - h01)
        return np.where(lower, z_lower, z_upper)


@dataclass
class Variant:
    """A physical variation of the robot (domain randomization), one compiled model each."""

    foot_friction: float = 0.6  # the Menagerie's foot spheres' (priority 1: theirs wins)
    added_mass: float = 0.0  # kg added to the battery (torso)
    com_shift: tuple = (0.0, 0.0, 0.0)  # m, the battery's position offset
    kp_scale: float = 1.0  # servo gains, all joints
    kd_scale: float = 1.0


@dataclass
class Robot:
    """A compiled G1 and the indices the trainer needs."""

    model: mujoco.MjModel
    act: np.ndarray  # actuator per G1 joint
    qpos: np.ndarray  # qpos address per G1 joint
    qvel: np.ndarray  # qvel address per G1 joint
    free_qpos: int
    free_qvel: int
    foot_geoms: np.ndarray
    sens: dict = field(default_factory=dict)  # name -> (adr, dim)
    variant: Variant = field(default_factory=Variant)

    def sensor(self, sensordata: np.ndarray, name: str) -> np.ndarray:
        adr, dim = self.sens[name]
        return sensordata[..., adr:adr + dim]


def _add_terrain(spec: mujoco.MjSpec, grid: Grid | None, floor: str = "floor") -> None:
    f = spec.geom(floor)
    if f is None:
        raise ValueError(f"no geom named {floor!r}")
    keep = dict(contype=f.contype, conaffinity=f.conaffinity, condim=f.condim,
                priority=f.priority, friction=np.array(f.friction), solmix=f.solmix,
                solref=np.array(f.solref), solimp=np.array(f.solimp), margin=f.margin,
                gap=f.gap, group=f.group, rgba=np.array(f.rgba), material=f.material)
    if grid is None:
        grid = Grid(np.zeros((2, 2)), -500.0, -500.0, 1000.0, 1000.0)
    spec.delete(f)
    lo, hi = float(grid.heights.min()), float(grid.heights.max())
    hf = spec.add_hfield(name=TERRAIN, nrow=grid.rows, ncol=grid.cols)
    hf.size = [0.5 * grid.dx * (grid.cols - 1), 0.5 * grid.dy * (grid.rows - 1),
               hi - lo if hi > lo else FLAT_RANGE, TERRAIN_BASE]
    hf.userdata = grid.heights.astype(np.float32).ravel().tolist()
    g = spec.worldbody.add_geom(name=TERRAIN, type=mujoco.mjtGeom.mjGEOM_HFIELD,
                                hfieldname=TERRAIN)
    g.pos = [grid.x0 + hf.size[0], grid.y0 + hf.size[1], lo]
    for k, v in keep.items():
        setattr(g, k, v)


def _add_battery(spec: mujoco.MjSpec, mass: float, pos) -> None:
    torso = spec.body("torso_link")
    b = torso.add_body(name="battery", pos=list(pos))
    b.mass = mass
    b.ipos = [0.0, 0.0, 0.0]
    b.iquat = [1.0, 0.0, 0.0, 0.0]
    k = mass / 3.0
    x2, y2, z2 = (h * h for h in BATTERY_HALF)
    b.inertia = [k * (y2 + z2), k * (x2 + z2), k * (x2 + y2)]
    b.explicitinertial = True


def _add_sensors(spec: mujoco.MjSpec) -> None:
    S = mujoco.mjtSensor
    O = mujoco.mjtObj
    for site in FOOT_SITES:
        spec.add_sensor(name=f"{site}_pos", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE,
                        objname=site)
        spec.add_sensor(name=f"{site}_vel", type=S.mjSENS_FRAMELINVEL, objtype=O.mjOBJ_SITE,
                        objname=site)
        spec.add_sensor(name=f"{site}_zaxis", type=S.mjSENS_FRAMEZAXIS, objtype=O.mjOBJ_SITE,
                        objname=site)
    spec.add_sensor(name="torso_zaxis", type=S.mjSENS_FRAMEZAXIS, objtype=O.mjOBJ_BODY,
                    objname="torso_link")
    # Contacts with the terrain: data "found force" (bits 0 and 1), reduced to the net force in
    # world axes (reduce 3), one record.
    found_force = (1 << 0) | (1 << 1)
    for body in FEET:
        spec.add_sensor(name=f"{body}_contact", type=S.mjSENS_CONTACT, objtype=O.mjOBJ_BODY,
                        objname=body, reftype=O.mjOBJ_GEOM, refname=TERRAIN,
                        intprm=[found_force, 3, 1])
    for body in FALL_BODIES:
        spec.add_sensor(name=f"{body}_contact", type=S.mjSENS_CONTACT, objtype=O.mjOBJ_BODY,
                        objname=body, reftype=O.mjOBJ_GEOM, refname=TERRAIN,
                        intprm=[1 << 0, 0, 1])
    for j in G1_JOINTS:
        spec.add_sensor(name=f"{j}_frc", type=S.mjSENS_ACTUATORFRC, objtype=O.mjOBJ_ACTUATOR,
                        objname=j)


def build_spec(menagerie: Path, grid: Grid | None, variant: Variant | None = None,
               sensors: bool = True) -> mujoco.MjSpec:
    v = variant or Variant()
    spec = mujoco.MjSpec.from_file(str(Path(menagerie) / "scene.xml"))
    _add_terrain(spec, grid)
    pos = tuple(p + d for p, d in zip(BATTERY_POS, v.com_shift))
    _add_battery(spec, BATTERY_MASS + v.added_mass, pos)
    spec.option.timestep = TIMESTEP
    if sensors:
        _add_sensors(spec)
    return spec


def _retune(m: mujoco.MjModel, v: Variant) -> None:
    """libcvc's engine::write for position mode, and the per-joint settings."""
    for i, name in enumerate(G1_JOINTS):
        a = m.actuator(name).id
        j = m.joint(name).id
        dof = m.jnt_dofadr[j]
        m.dof_armature[dof] = ARMATURE
        m.dof_frictionloss[dof] = FRICTIONLOSS
        kp = KP[i] * v.kp_scale
        kd = KD[i] * v.kd_scale
        m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[a, :] = 0.0
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[a, :] = 0.0
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kd
        m.actuator_ctrllimited[a] = 0  # clamp_targets = false
        # forcelimited and forcerange: the Menagerie's, kept.


def build(menagerie: Path, grid: Grid | None, variant: Variant | None = None,
          sensors: bool = True) -> Robot:
    v = variant or Variant()
    m = build_spec(menagerie, grid, v, sensors).compile()
    _retune(m, v)
    foot = []
    for b in FEET:
        bid = m.body(b).id
        foot += [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid
                 and (m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0)]
    foot = np.array(sorted(set(foot)), dtype=np.int64)
    m.geom_friction[foot, 0] = v.foot_friction
    act = np.array([m.actuator(n).id for n in G1_JOINTS])
    jid = [m.joint(n).id for n in G1_JOINTS]
    sens = {}
    for s in range(m.nsensor):
        sens[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)] = (int(m.sensor_adr[s]),
                                                                     int(m.sensor_dim[s]))
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    return Robot(model=m, act=act, qpos=np.array([m.jnt_qposadr[j] for j in jid]),
                 qvel=np.array([m.jnt_dofadr[j] for j in jid]),
                 free_qpos=int(m.jnt_qposadr[free]), free_qvel=int(m.jnt_dofadr[free]),
                 foot_geoms=foot, sens=sens, variant=v)


def with_variant(base: Robot, v: Variant) -> Robot:
    """BASE's model with V's friction, gains and battery mass (a copy; same terrain)."""
    m = copy.copy(base.model)
    _retune(m, v)
    m.geom_friction[base.foot_geoms, 0] = v.foot_friction
    bat = m.body("battery").id
    mass = BATTERY_MASS + v.added_mass
    m.body_mass[bat] = mass
    k = mass / 3.0
    x2, y2, z2 = (h * h for h in BATTERY_HALF)
    m.body_inertia[bat] = [k * (y2 + z2), k * (x2 + z2), k * (x2 + y2)]
    m.body_pos[bat] = [p + d for p, d in zip(BATTERY_POS, v.com_shift)]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    r = copy.copy(base)
    r.model = m
    r.variant = v
    return r


def total_mass(m: mujoco.MjModel) -> float:
    return float(m.body_mass.sum())
