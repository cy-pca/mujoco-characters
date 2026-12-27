"""Velocity-command walking for the Unitree G1: pretrained policies run with numpy.

A :class:`Walker` takes any MuJoCo model that contains the Menagerie G1 (the
plain ``scene.xml`` or a scene written by ``mjchar skin``), gives the robot the
servo gains its policy was trained with, and turns velocity commands
``(vx, vy, wz)`` — forward m/s, left m/s, yaw rate rad/s, in the robot's
heading frame — into joint targets at 50 Hz.

Five pretrained policies are bundled (``src/mjchar/policies/README.md`` has
their sources, licences and conversion):

``g1-rlgym``
    unitreerobotics/unitree_rl_gym's G1 (Isaac Gym, BSD-3-Clause): a 64-unit
    LSTM driving the 12 leg joints; the waist and arms are held still.
``g1-rough``
    g1-rlgym trained on in MuJoCo (this repo's ``training/g1train``) over rough
    and sloped ground, on the G1 at 35 kg with its battery: the same network,
    other weights.
``g1-arms``
    g1-rough trained on to swing its arms as it walks (shoulders and elbows).
``g1-rllab``
    unitreerobotics/unitree_rl_lab's G1-29dof velocity v0 (Isaac Lab,
    Apache-2.0): an MLP driving all 29 joints, trained for yaw rates up to only
    0.2 rad/s.
``g1-playground``
    google-deepmind/mujoco_playground's G1 joystick (MJX, Apache-2.0): an MLP
    driving all 29 joints.

    from mjchar.locomotion import Walker
    w = Walker(model)            # default policy: g1-rlgym
    w.reset(data)
    w.set_command(0.5, 0.0, 0.3)
    while ...:
        w.step(data)             # one 20 ms control period (10 physics steps)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

POLICY_DIR = Path(__file__).resolve().parent / "policies"

LEG_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
G1_JOINTS = LEG_JOINTS + WAIST_JOINTS + ARM_JOINTS  # Menagerie (and Unitree SDK motor) order

STAND_HEIGHT = 0.79  # pelvis height the policies start from (m)
FALL_HEIGHT = 0.50  # pelvis below this, or torso tilted past FALL_TILT, counts as a fall
FALL_TILT = np.radians(60.0)


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def _swish(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _load(name: str) -> dict[str, np.ndarray]:
    with np.load(POLICY_DIR / name, allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


@dataclass
class Servo:
    """Per-joint servo settings over G1_JOINTS; None keeps the scene's value."""

    kp: np.ndarray
    kd: np.ndarray
    pose: np.ndarray  # stand pose; also the target of joints the policy does not drive
    armature: np.ndarray | None = None
    damping: np.ndarray | None = None
    frictionloss: np.ndarray | None = None
    clip_targets: bool = False  # keep the actuators' ctrlrange (joint range) limits


@dataclass
class State:
    """What the policies observe, computed once per control period."""

    q: np.ndarray  # joint positions, G1_JOINTS order
    dq: np.ndarray
    ang_vel_b: np.ndarray  # pelvis angular velocity in the pelvis frame
    lin_vel_b: np.ndarray  # pelvis linear velocity in the pelvis frame
    gravity_b: np.ndarray  # unit gravity in the pelvis frame
    R: np.ndarray  # pelvis orientation (world from body)
    t: float  # policy time since reset (s), counted after this period's physics


class Policy:
    """Base class: a pretrained velocity-command policy for the G1."""

    name = ""
    joints: list[str] = []  # joints the actions drive, in action order
    action_scale = 0.25
    ctrl_dt = 0.02
    sim_dt = 0.002
    # Command limits it was trained for: (vx, vy, wz) rows of (min, max).
    ranges = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    # Whether the Walker's tracking-error integrator (Corrector) is on by default.
    correct = True

    def __init__(self):
        self.idx = np.array([G1_JOINTS.index(j) for j in self.joints])
        self.default = self.servo().pose[self.idx]
        self.reset()

    def servo(self) -> Servo:
        raise NotImplementedError

    def reset(self) -> None:
        self.last = np.zeros(len(self.joints))

    def act(self, s: State, cmd: np.ndarray) -> np.ndarray:
        """Joint targets (G1_JOINTS order entries for self.joints)."""
        raise NotImplementedError


class RlGymG1(Policy):
    """unitree_rl_gym G1 (12 leg joints, LSTM 64 + MLP 32, ELU)."""

    name = "g1-rlgym"
    weights = "g1_rlgym.npz"
    joints = LEG_JOINTS
    action_scale = 0.25
    # Trained on +-1 in each axis; sideways beyond 0.5 m/s and fast backward walking are
    # not reached in MuJoCo (mjchar walk --bench), so the walker stops at what it tracks.
    ranges = np.array([[-0.8, 1.0], [-0.5, 0.5], [-1.0, 1.0]])
    period = 0.8  # gait clock

    def __init__(self):
        w = _load(self.weights)
        self.wi, self.wh, self.b = w["lstm.wi"], w["lstm.wh"], w["lstm.b"]
        self.mlp = [(w["layer0.w"], w["layer0.b"]), (w["layer1.w"], w["layer1.b"])]
        self.nh = self.wh.shape[0]
        super().__init__()

    def servo(self) -> Servo:
        n = len(G1_JOINTS)
        kp, kd, pose = np.zeros(n), np.zeros(n), np.zeros(n)
        kp[:12] = [100, 100, 100, 150, 40, 40] * 2
        kd[:12] = [2, 2, 2, 4, 2, 2] * 2
        pose[:12] = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2
        kp[12:15], kd[12:15] = 200.0, 5.0  # the policy's model had a rigid waist and arms
        kp[15:], kd[15:] = 40.0, 2.0
        return Servo(kp, kd, pose, armature=np.full(n, 0.01), frictionloss=np.zeros(n))

    def reset(self) -> None:
        super().reset()
        self.h = np.zeros(self.nh)
        self.c = np.zeros(self.nh)

    def forward(self, x: np.ndarray) -> np.ndarray:
        g = x @ self.wi + self.h @ self.wh + self.b
        i, f, gg, o = np.split(g, 4)
        self.c = _sigmoid(f) * self.c + _sigmoid(i) * np.tanh(gg)
        self.h = _sigmoid(o) * np.tanh(self.c)
        y = _elu(self.h @ self.mlp[0][0] + self.mlp[0][1])
        return y @ self.mlp[1][0] + self.mlp[1][1]

    def act(self, s: State, cmd: np.ndarray) -> np.ndarray:
        ph = 2 * np.pi * ((s.t % self.period) / self.period)
        obs = np.concatenate([
            s.ang_vel_b * 0.25, s.gravity_b, cmd * (2.0, 2.0, 0.25),
            s.q[self.idx] - self.default, s.dq[self.idx] * 0.05, self.last,
            (np.sin(ph), np.cos(ph)),
        ])
        self.last = self.forward(obs)
        return self.last * self.action_scale + self.default


class RoughG1(RlGymG1):
    """g1-rlgym trained on in MuJoCo over rough and sloped ground (training/g1train): the same
    network, observations, actions and servos, other weights."""

    name = "g1-rough"
    weights = "g1_rough.npz"


# g1-arms' arm joints and their pose while walking (libcvc's g1_walk_policy::arm_joints() and
# arm_pose()): each arm's shoulder pitch and roll and elbow, hanging a little out from the body,
# the elbow 25 degrees from straight.
ARM_JOINTS = [f"{s}_{j}_joint" for s in ("left", "right")
              for j in ("shoulder_pitch", "shoulder_roll", "elbow")]
ARM_POSE = [0.0, 0.1, 1.15, 0.0, -0.1, 1.15]


class ArmsG1(RlGymG1):
    """g1-rough trained on to swing its arms as it walks, each against its own leg: the same
    observations with each arm joint's angle less ARM_POSE, speed x 0.05 and last action after
    them, and six more actions (x 0.25 plus ARM_POSE)."""

    name = "g1-arms"
    weights = "g1_arms.npz"
    joints = LEG_JOINTS + ARM_JOINTS

    def servo(self) -> Servo:
        s = super().servo()
        for j, p in zip(ARM_JOINTS, ARM_POSE):
            s.pose[G1_JOINTS.index(j)] = p
        return s

    def act(self, s: State, cmd: np.ndarray) -> np.ndarray:
        ph = 2 * np.pi * ((s.t % self.period) / self.period)
        legs, arms = self.idx[:12], self.idx[12:]
        obs = np.concatenate([
            s.ang_vel_b * 0.25, s.gravity_b, cmd * (2.0, 2.0, 0.25),
            s.q[legs] - self.default[:12], s.dq[legs] * 0.05, self.last[:12],
            (np.sin(ph), np.cos(ph)),
            s.q[arms] - self.default[12:], s.dq[arms] * 0.05, self.last[12:],
        ])
        self.last = self.forward(obs)
        return self.last * self.action_scale + self.default


# unitree_rl_lab's Isaac Lab joint order, as indices into G1_JOINTS (deploy.yaml joint_ids_map).
RLLAB_ORDER = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]


class RlLabG1(Policy):
    """unitree_rl_lab G1-29dof velocity v0 (MLP 512-256-128, ELU, 5-step history)."""

    name = "g1-rllab"
    joints = [G1_JOINTS[i] for i in RLLAB_ORDER]
    action_scale = 0.25
    ranges = np.array([[-0.5, 1.0], [-0.3, 0.3], [-0.2, 0.2]])
    correct = False  # tracks to a few cm/s on its own; the integrator only hurts its push recovery
    history = 5

    def __init__(self):
        w = _load("g1_rllab.npz")
        self.mlp = [(w[f"layer{i}.w"], w[f"layer{i}.b"]) for i in range(4)]
        super().__init__()

    def servo(self) -> Servo:
        n = len(G1_JOINTS)
        kp_p = [100, 100, 200, 100, 100, 200, 100, 100, 200, 150, 150, 40, 40, 40, 40, 40, 40, 40, 40,
                40, 40, 40, 40, 40, 40, 40, 40, 40, 40]
        kd_p = [2, 2, 5, 2, 2, 5, 2, 2, 5, 4, 4, 10, 10, 2, 2, 10, 10, 2, 2, 10, 10, 10, 10, 10, 10,
                10, 10, 10, 10]
        pose_p = [-0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 0.3, -0.2, -0.2, 0.25, -0.25,
                  0.0, 0.0, 0.0, 0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0]
        kp, kd, pose = np.zeros(n), np.zeros(n), np.zeros(n)
        kp[RLLAB_ORDER], kd[RLLAB_ORDER], pose[RLLAB_ORDER] = kp_p, kd_p, pose_p
        return Servo(kp, kd, pose, armature=np.full(n, 0.01), frictionloss=np.zeros(n))

    def reset(self) -> None:
        super().reset()
        self.hist = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        for i, (W, b) in enumerate(self.mlp):
            x = x @ W + b
            if i < len(self.mlp) - 1:
                x = _elu(x)
        return x

    def act(self, s: State, cmd: np.ndarray) -> np.ndarray:
        terms = [s.ang_vel_b * 0.2, s.gravity_b, cmd.copy(), s.q[self.idx] - self.default,
                 s.dq[self.idx] * 0.05, self.last.copy()]
        if self.hist is None:  # like Isaac Lab, a fresh history repeats the first frame
            self.hist = [[t] * self.history for t in terms]
        else:
            for h, t in zip(self.hist, terms):
                h.pop(0)
                h.append(t)
        obs = np.concatenate([np.concatenate(h) for h in self.hist])  # term-major, oldest first
        self.last = self.forward(obs)
        return self.last * self.action_scale + self.default


class PlaygroundG1(Policy):
    """mujoco_playground G1 joystick (MLP 512-256-128, swish, tanh head)."""

    name = "g1-playground"
    joints = G1_JOINTS
    action_scale = 0.5
    ranges = np.array([[-1.0, 1.0], [-0.5, 0.5], [-1.0, 1.0]])
    gait_freq = 1.5
    imu = np.array([0.04525, 0.0, -0.08339])  # imu_in_pelvis site, pelvis frame

    def __init__(self):
        self.w = _load("g1_playground.npz")
        self.mlp = [(self.w[f"layer{i}.w"], self.w[f"layer{i}.b"]) for i in range(4)]
        super().__init__()

    def servo(self) -> Servo:
        w = self.w
        return Servo(w["kp"], w["kd"], w["default_pose"], armature=w["armature"], damping=w["damping"],
                     frictionloss=w["frictionloss"], clip_targets=True)

    def reset(self) -> None:
        super().reset()
        self.phase = np.array([0.0, np.pi])

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = (x - self.w["obs_mean"]) * self.w["obs_rstd"]
        for i, (W, b) in enumerate(self.mlp):
            x = x @ W + b
            if i < len(self.mlp) - 1:
                x = _swish(x)
        return np.tanh(x[: len(self.joints)])  # the head's first half is the mean action

    def act(self, s: State, cmd: np.ndarray) -> np.ndarray:
        linvel = s.lin_vel_b + np.cross(s.ang_vel_b, self.imu)
        obs = np.concatenate([
            linvel, s.ang_vel_b, s.gravity_b, cmd, s.q - self.default, s.dq, self.last,
            np.cos(self.phase), np.sin(self.phase),
        ])
        self.last = self.forward(obs)
        dphase = 2 * np.pi * self.gait_freq * self.ctrl_dt
        self.phase = np.fmod(self.phase + dphase + np.pi, 2 * np.pi) - np.pi
        return self.last * self.action_scale + self.default


POLICIES: dict[str, type[Policy]] = {p.name: p for p in (RlGymG1, RoughG1, ArmsG1, RlLabG1,
                                                         PlaygroundG1)}
DEFAULT_POLICY = "g1-rlgym"


def make_policy(name: str) -> Policy:
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {', '.join(POLICIES)}") from None


@dataclass
class Limits:
    """How fast the commanded velocity may change (per second), so steps become ramps."""

    accel: tuple[float, float, float] = (1.5, 1.5, 3.0)


@dataclass
class Corrector:
    """Optional outer loop: integrates the tracking error into the command the policy sees.

    The policies do not track commands exactly (one drifts forward at zero command,
    another turns at half the commanded rate). This adds ``ki * integral(cmd - measured)``
    per axis, clamped, and bleeds the integral when the robot is told to stop.
    """

    ki: tuple[float, float, float] = (0.8, 0.8, 1.2)
    clamp: tuple[float, float, float] = (0.3, 0.3, 0.5)
    # The pelvis sways and twists with every step, so the measured velocity is
    # low-passed over about a gait cycle; the error is clipped so that a push
    # (a large, brief error) does not wind the integral up.
    tau: float = 0.4
    err_clip: tuple[float, float, float] = (0.25, 0.25, 0.3)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    filt: np.ndarray | None = None

    def update(self, cmd: np.ndarray, measured: np.ndarray, dt: float) -> np.ndarray:
        a = min(1.0, dt / self.tau)
        self.filt = measured.copy() if self.filt is None else self.filt + a * (measured - self.filt)
        err = np.clip(cmd - self.filt, -np.asarray(self.err_clip), self.err_clip)
        self.bias = np.clip(self.bias + np.asarray(self.ki) * err * dt, -np.asarray(self.clamp), self.clamp)
        return cmd + self.bias

    def reset(self) -> None:
        self.bias[:] = 0.0
        self.filt = None


def _yaw(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


class Walker:
    """Run a G1 walking policy on a model that contains the Menagerie G1.

    The constructor changes ``model`` in place: the G1's actuators become the PD
    servos the policy was trained with, and the physics step becomes the
    policy's (2 ms). Bodies, geoms and any skin are left alone.

    ``correct`` turns the tracking-error integrator on or off; None uses the
    policy's default (on for g1-rlgym and g1-playground, off for g1-rllab).
    """

    def __init__(self, model: mujoco.MjModel, policy: str | Policy = DEFAULT_POLICY, *,
                 correct: bool | None = None, limits: Limits | None = None):
        self.model = model
        self.policy = make_policy(policy) if isinstance(policy, str) else policy
        p = self.policy
        try:
            jids = [model.joint(j).id for j in G1_JOINTS]
        except KeyError as e:
            raise ValueError(f"model has no G1 joint {e}; mjchar walk needs the Menagerie Unitree G1") from None
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([model.jnt_dofadr[j] for j in jids])
        self.act = np.full(len(G1_JOINTS), -1)
        for a in range(model.nu):
            if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_trnid[a, 0] in jids:
                self.act[jids.index(model.actuator_trnid[a, 0])] = a
        if (self.act < 0).any():
            missing = [G1_JOINTS[i] for i in np.flatnonzero(self.act < 0)]
            raise ValueError(f"no actuator for {', '.join(missing)}")
        self.pelvis = model.body("pelvis").id
        self.torso = model.body("torso_link").id
        root = model.body_jntadr[self.pelvis]
        if root < 0 or model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("the G1's pelvis needs a free joint")
        self.root_q = model.jnt_qposadr[root]
        self.root_v = model.jnt_dofadr[root]
        self._retune()
        self.limits = limits or Limits()
        self.corrector = Corrector() if (p.correct if correct is None else correct) else None
        self.target = np.zeros(3)  # what was asked for
        self.command = np.zeros(3)  # after rate limiting: what the policy is tracking
        self.steps = 0

    # ------------------------------------------------------------------ model
    def _retune(self) -> None:
        m, s = self.model, self.policy.servo()
        m.opt.timestep = self.policy.sim_dt
        self.nsub = int(round(self.policy.ctrl_dt / self.policy.sim_dt))
        for i, a in enumerate(self.act):
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a, :] = 0.0
            m.actuator_biasprm[a, :] = 0.0
            m.actuator_gainprm[a, 0] = s.kp[i]
            m.actuator_biasprm[a, 1] = -s.kp[i]
            m.actuator_biasprm[a, 2] = -s.kd[i]
            if not s.clip_targets:
                m.actuator_ctrllimited[a] = 0
            dof = self.vadr[i]
            if s.armature is not None:
                m.dof_armature[dof] = s.armature[i]
            if s.damping is not None:
                m.dof_damping[dof] = s.damping[i]
            if s.frictionloss is not None:
                m.dof_frictionloss[dof] = s.frictionloss[i]
        self.pose = s.pose.copy()

    # ------------------------------------------------------------------ commands
    def set_command(self, vx: float, vy: float = 0.0, wz: float = 0.0) -> np.ndarray:
        """Ask for a velocity (heading frame); clipped to what the policy was trained for."""
        r = self.policy.ranges
        self.target = np.clip(np.array([vx, vy, wz], float), r[:, 0], r[:, 1])
        return self.target

    def _ramp(self, dt: float) -> None:
        step = np.asarray(self.limits.accel) * dt
        self.command += np.clip(self.target - self.command, -step, step)

    # ------------------------------------------------------------------ state
    def reset(self, data: mujoco.MjData, xy=(0.0, 0.0), yaw: float = 0.0) -> None:
        """Stand the robot at (x, y) facing `yaw`, at rest, and restart the policy."""
        m = self.model
        mujoco.mj_resetData(m, data)
        data.qpos[self.root_q:self.root_q + 3] = (xy[0], xy[1], STAND_HEIGHT)
        data.qpos[self.root_q + 3:self.root_q + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        data.qpos[self.qadr] = self.pose
        data.ctrl[self.act] = self.pose
        mujoco.mj_forward(m, data)
        # put the feet's contact spheres on the ground (Menagerie G1: four per foot)
        feet = {m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
        zs = [data.geom_xpos[g][2] - m.geom_size[g][0] for g in range(m.ngeom)
              if m.geom_bodyid[g] in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
              and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if zs:
            data.qpos[self.root_q + 2] -= min(zs) - 0.001
            mujoco.mj_forward(m, data)
        self.policy.reset()
        self.command[:] = 0.0
        self.target[:] = 0.0
        if self.corrector:
            self.corrector.reset()
        self.steps = 0

    def state(self, data: mujoco.MjData) -> State:
        R = data.xmat[self.pelvis].reshape(3, 3).copy()
        v = data.qvel[self.root_v:self.root_v + 6]
        return State(
            q=data.qpos[self.qadr].copy(), dq=data.qvel[self.vadr].copy(),
            ang_vel_b=v[3:6].copy(),  # a free joint's angular velocity is in the body frame
            lin_vel_b=R.T @ v[0:3], gravity_b=R.T @ np.array([0.0, 0.0, -1.0]), R=R,
            t=(self.steps + 1) * self.policy.ctrl_dt,
        )

    def measured(self, data: mujoco.MjData) -> np.ndarray:
        """Pelvis velocity in the heading frame: (forward m/s, left m/s, yaw rate rad/s)."""
        R = data.xmat[self.pelvis].reshape(3, 3)
        c, s = np.cos(_yaw(R)), np.sin(_yaw(R))
        v = data.qvel[self.root_v:self.root_v + 3]
        wz = (R @ data.qvel[self.root_v + 3:self.root_v + 6])[2]
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], wz])

    def heading(self, data: mujoco.MjData) -> float:
        return _yaw(data.xmat[self.pelvis].reshape(3, 3))

    def fallen(self, data: mujoco.MjData) -> bool:
        up = data.xmat[self.torso].reshape(3, 3)[2, 2]
        return data.xpos[self.pelvis][2] < FALL_HEIGHT or up < np.cos(FALL_TILT)

    # ------------------------------------------------------------------ control
    def control(self, data: mujoco.MjData) -> None:
        """Compute this period's joint targets from the current state and command."""
        dt = self.policy.ctrl_dt
        self._ramp(dt)
        cmd = self.command
        if self.corrector:
            cmd = self.corrector.update(self.command, self.measured(data), dt)
            r = self.policy.ranges
            cmd = np.clip(cmd, r[:, 0] - self.corrector.clamp, r[:, 1] + self.corrector.clamp)
        s = self.state(data)
        targets = self.pose.copy()
        targets[self.policy.idx] = self.policy.act(s, cmd)
        data.ctrl[self.act] = targets

    def step(self, data: mujoco.MjData) -> None:
        """One control period: policy, then `nsub` physics steps."""
        self.control(data)
        for _ in range(self.nsub):
            mujoco.mj_step(self.model, data)
        self.steps += 1
