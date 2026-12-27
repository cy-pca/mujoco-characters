"""The G1 walking on rough and sloped ground, N worlds at once on the GPU (MuJoCo Warp).

Observations, actions and timing are libcvc's cvc::physics::g1_walk_policy's, so a trained actor
runs there unchanged:

- every 20 ms the actor observes 47 numbers: the pelvis's spin x 0.25 (pelvis axes), gravity in
  pelvis axes, the command x (2, 2, 0.25), the 12 leg angles less their stand pose, the leg speeds
  x 0.05, its last action, and the sine and cosine of a 0.8 s gait clock at (k + 1) x 20 ms, k the
  control periods since it started;
- its 12 actions x 0.25 plus the stand pose are the legs' targets; the waist and arms hold the
  stand pose; then 10 MuJoCo steps of 2 ms.

With arms (EnvCfg.arms) the actor also swings its arms: 18 more observations after those 47 (each
arm's shoulder pitch and roll and elbow: angles less ARM_POSE, speeds x 0.05, last action) and 6
more actions (x 0.25 plus ARM_POSE), rewarded for swinging each arm against its own leg (the
shoulder's pitch following minus ARM_SWING times the hip's pitch about its recent mean) with the
elbow and shoulder roll near ARM_POSE.

The critic sees more (privileged): the true pelvis velocity, the ground around and under the
robot, the feet's forces and heights, and the randomized physics. Rewards follow unitree_rl_gym's
G1 (legged_gym), made terrain-relative where it matters (heights over the ground below, vertical
speed less the ground's slope), with small torque and power terms so the gait stays efficient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch
import warp as wp

import mujoco_warp as mjw

from . import model as M
from .terrain import Terrain, TerrainSpec

PERIOD = 0.8  # s, the gait clock's
ARM_IDX, ARM_POSE = M.ARM_IDX, M.ARM_POSE  # the arms (EnvCfg.arms) and their walking pose
ARM_SWING = 0.8  # the shoulder's pitch against the hip's, about their means
ARM_EMA = 0.8  # s, the hip pitch's running mean
STANCE = 0.55  # fraction of the gait period a leg stands
STAND_HEIGHT = 0.7842  # pelvis over the ground in the stand pose, feet down (measured)


@dataclass
class Rewards:
    # unitree_rl_gym G1 (legged_gym/envs/g1/g1_config.py), each times dt per period.
    tracking_lin_vel: float = 1.0
    tracking_ang_vel: float = 0.5
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    orientation: float = -1.0
    base_height: float = -10.0
    dof_acc: float = -2.5e-7
    dof_vel: float = -1e-3
    action_rate: float = -0.01
    dof_pos_limits: float = -5.0
    alive: float = 0.15
    hip_pos: float = -1.0
    contact_no_vel: float = -0.2
    feet_swing_height: float = -20.0
    contact: float = 0.18
    # Added for rough ground and efficiency.
    torques: float = -1e-5
    power: float = -2e-4
    stumble: float = -0.5
    termination: float = -2.0
    # With arms.
    arm_swing: float = 0.5
    arm_pose: float = 0.3
    arm_swing_sigma: float = 0.02
    arm_pose_sigma: float = 0.05
    tracking_sigma: float = 0.25
    base_height_target: float = 0.78
    swing_height_target: float = 0.08
    soft_dof_limit: float = 0.9


@dataclass
class EnvCfg:
    num_envs: int = 4096
    episode_s: float = 20.0
    terrain: TerrainSpec | None = field(default_factory=TerrainSpec)
    curriculum: bool = True
    init_level_max: int = 3
    # Commands (heading frame): a little past libcvc's clip (vx -0.8..1, vy +-0.5, wz +-1), since
    # its integral term adds up to 0.3 m/s and 0.5 rad/s to what the policy sees.
    vx: tuple = (-1.0, 1.2)
    vy: tuple = (-0.6, 0.6)
    wz: tuple = (-1.2, 1.2)
    zero_command: float = 0.1  # fraction of commands that are zero
    resample_s: float = 10.0
    # Pushes: every push_s (a range), the pelvis's horizontal velocity gets up to +- push_v.
    push_s: tuple = (4.0, 8.0)
    push_v: float = 1.0
    # Domain randomization, per world, drawn at each reset.
    friction: tuple = (0.3, 1.25)
    added_mass: tuple = (-1.0, 2.0)  # kg on the battery
    kp_scale: tuple = (0.9, 1.1)
    kd_scale: tuple = (0.8, 1.2)
    joint_noise: float = 0.05  # rad on the legs at a reset
    obs_noise: bool = True
    rewards: Rewards = field(default_factory=Rewards)
    seed: int = 0
    nconmax: int = 64
    njmax: int = 256
    arms: bool = False


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) w x y z -> (N, 3, 3) world from body."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


class TorchGrid:
    """model.Grid's height lookup (MuJoCo's triangles) on the GPU."""

    def __init__(self, g: M.Grid, device):
        self.h = torch.tensor(g.heights, dtype=torch.float32, device=device)
        self.x0, self.y0, self.dx, self.dy = g.x0, g.y0, g.dx, g.dy
        self.rows, self.cols = g.heights.shape

    def height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        u = ((x - self.x0) / self.dx).clamp(0.0, self.cols - 1)
        v = ((y - self.y0) / self.dy).clamp(0.0, self.rows - 1)
        # The cell's index held inside the grid (float32 can round u up to cols - 1).
        c = u.floor().long().clamp(0, self.cols - 2)
        r = v.floor().long().clamp(0, self.rows - 2)
        fu = (u - c).clamp(0.0, 1.0)
        fv = (v - r).clamp(0.0, 1.0)
        h = self.h
        h00 = h[r, c]
        h10 = h[r, c + 1]
        h01 = h[r + 1, c]
        h11 = h[r + 1, c + 1]
        lower = fu >= fv
        zl = h00 + fu * (h10 - h00) + fv * (h11 - h10)
        zu = h00 + fv * (h01 - h00) + fu * (h11 - h01)
        return torch.where(lower, zl, zu)


class G1Env:
    def __init__(self, cfg: EnvCfg, menagerie, device: str = "cuda:0"):
        self.cfg = cfg
        self.arms = cfg.arms
        self.num_obs = 65 if cfg.arms else 47
        self.num_actions = 18 if cfg.arms else 12
        self.device = dev = torch.device(device)
        self.N = N = cfg.num_envs
        self.dt = M.CONTROL_DT
        self.max_steps = int(round(cfg.episode_s / self.dt))
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(cfg.seed)

        self.terrain = Terrain(cfg.terrain) if cfg.terrain is not None else None
        grid = self.terrain.grid if self.terrain else None
        self.robot = r = M.build(menagerie, grid)
        m = r.model
        self.grid = TorchGrid(grid if grid else M.Grid(np.zeros((2, 2)), -500, -500, 1000, 1000),
                              dev)

        # The start: the stand pose at rest, the pelvis at its standing height.
        d = mujoco.MjData(m)
        d.qpos[r.qpos] = M.POSE
        d.qpos[2] = STAND_HEIGHT
        d.ctrl[r.act] = M.POSE
        mujoco.mj_forward(m, d)
        wp.init()
        self.mw = mjw.put_model(m)
        self.dw = mjw.put_data(m, d, nworld=N, nconmax=cfg.nconmax, njmax=cfg.njmax)
        self._batch_model()

        t = wp.to_torch
        self.qpos = t(self.dw.qpos)  # (N, nq)
        self.qvel = t(self.dw.qvel)
        self.ctrl = t(self.dw.ctrl)
        self.sens = t(self.dw.sensordata)
        self.qacc_ws = t(self.dw.qacc_warmstart)
        self.time = t(self.dw.time)

        self.qadr = torch.tensor(r.qpos, device=dev)
        self.vadr = torch.tensor(r.qvel, device=dev)
        self.act_idx = torch.tensor(r.act, device=dev)
        self.pose = torch.tensor(M.POSE, dtype=torch.float32, device=dev)
        self.leg_pose = self.pose[:M.NLEG]
        # The joints the actor drives, and the pose its actions are about.
        self.act_joints = torch.tensor(list(range(M.NLEG)) + (ARM_IDX if cfg.arms else []),
                                       device=dev)
        self.walk_pose = self.pose.clone()
        if cfg.arms:
            self.walk_pose[ARM_IDX] = torch.tensor(ARM_POSE, device=dev)
        self.act_pose = self.walk_pose[self.act_joints]
        self.hip_ema = torch.zeros(cfg.num_envs, 2, dtype=torch.float32, device=dev)
        lo = torch.tensor([m.jnt_range[m.joint(n).id][0] for n in M.LEG_JOINTS], device=dev)
        hi = torch.tensor([m.jnt_range[m.joint(n).id][1] for n in M.LEG_JOINTS], device=dev)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self.soft_lo = mid - cfg.rewards.soft_dof_limit * half
        self.soft_hi = mid + cfg.rewards.soft_dof_limit * half
        self._sadr = {k: v for k, v in r.sens.items()}

        # Per-world state.
        f32 = dict(dtype=torch.float32, device=dev)
        self.cmd = torch.zeros(N, 3, **f32)
        self.last_action = torch.zeros(N, self.num_actions, **f32)
        self.last_dq = torch.zeros(N, self.num_actions, **f32)
        self.step_count = torch.zeros(N, dtype=torch.long, device=dev)
        self.resample_at = torch.zeros(N, dtype=torch.long, device=dev)
        self.push_at = torch.zeros(N, dtype=torch.long, device=dev)
        self.level = torch.zeros(N, dtype=torch.long, device=dev)
        self.kind = torch.zeros(N, dtype=torch.long, device=dev)
        self.origin = torch.zeros(N, 3, **f32)
        self.friction = torch.zeros(N, **f32)
        self.mass = torch.zeros(N, **f32)
        self.kp_scale = torch.ones(N, **f32)
        self.track_err = torch.zeros(N, **f32)  # summed per episode
        self.ep_return = torch.zeros(N, **f32)
        self.air_time = torch.zeros(N, 2, **f32)
        if self.terrain:
            s = cfg.terrain
            self.n_levels, self.n_kinds = s.levels, len(s.kinds)
            self.tile = s.tile
            self.level = torch.randint(0, cfg.init_level_max + 1, (N,), device=dev,
                                       generator=self.gen)
            self.kind = torch.randint(0, self.n_kinds, (N,), device=dev, generator=self.gen)
        # The height scan the critic sees: a 7 x 7 grid at 0.2 m in the heading frame.
        g = torch.arange(-3, 4, device=dev, dtype=torch.float32) * 0.2
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        self.scan = torch.stack([gx.ravel(), gy.ravel()], -1)  # (49, 2)
        self.num_priv = self.num_obs + 3 + 1 + 2 + 2 + 6 + 4 + 49
        self._capture()
        self.reset_idx(torch.arange(N, device=dev))
        self.extras = {}

    # --- model batches -------------------------------------------------------------------------

    def _batch_model(self):
        """Per-world copies of the fields the randomization changes."""
        N = self.N
        mw = self.mw

        def per_world(name):
            a = getattr(mw, name)
            n = a.numpy()
            setattr(mw, name, wp.array(np.repeat(n[:1], N, axis=0), dtype=a.dtype))
            return wp.to_torch(getattr(mw, name))

        self.m_friction = per_world("geom_friction")  # (N, ngeom, 3)
        self.m_mass = per_world("body_mass")  # (N, nbody)
        self.m_inertia = per_world("body_inertia")  # (N, nbody, 3)
        self.m_gain = per_world("actuator_gainprm")  # (N, nu, 10)
        self.m_bias = per_world("actuator_biasprm")
        self.base_gain = self.m_gain[0].clone()
        self.base_bias = self.m_bias[0].clone()
        self.foot_geoms = torch.tensor(self.robot.foot_geoms, device=self.device)
        self.battery = self.robot.model.body("battery").id

    def _capture(self):
        mjw.step(self.mw, self.dw)  # compile
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(M.DECIMATION):
                mjw.step(self.mw, self.dw)
        self.graph = cap.graph

    # --- helpers -------------------------------------------------------------------------------

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)

    def s(self, name):
        a, d = self._sadr[name]
        return self.sens[:, a:a + d]

    def _resample_commands(self, ids):
        n = len(ids)
        c = self.cfg
        cmd = torch.stack([self._u(n, *c.vx), self._u(n, *c.vy), self._u(n, *c.wz)], -1)
        zero = torch.rand(n, device=self.device, generator=self.gen) < c.zero_command
        cmd[zero] = 0.0
        self.cmd[ids] = cmd
        k = int(round(c.resample_s / self.dt))
        self.resample_at[ids] = self.step_count[ids] + k

    def reset_idx(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        c = self.cfg
        n = len(ids)
        dev = self.device
        if self.terrain:
            ox, oy, _ = self.terrain.origin(self.level[ids].cpu().numpy(),
                                            self.kind[ids].cpu().numpy())
            ox = torch.tensor(ox, dtype=torch.float32, device=dev)
            oy = torch.tensor(oy, dtype=torch.float32, device=dev)
        else:
            ox = torch.zeros(n, device=dev)
            oy = torch.zeros(n, device=dev)
        x = ox + self._u(n, -0.5, 0.5)
        y = oy + self._u(n, -0.5, 0.5)
        ground = self.grid.height(x, y)
        yaw = self._u(n, -math.pi, math.pi)
        q = self.qpos[ids]
        q[:] = 0.0
        q[:, 0], q[:, 1], q[:, 2] = x, y, ground + STAND_HEIGHT + 0.003
        q[:, 3] = torch.cos(0.5 * yaw)
        q[:, 6] = torch.sin(0.5 * yaw)
        q[:, self.qadr] = self.walk_pose
        q[:, self.qadr[:12]] += self._u((n, 12), -c.joint_noise, c.joint_noise)
        self.qpos[ids] = q
        self.qvel[ids] = 0.0
        self.qacc_ws[ids] = 0.0
        self.time[ids] = 0.0
        ctrl = torch.empty(n, self.ctrl.shape[1], device=dev)
        ctrl[:, self.act_idx] = self.walk_pose
        self.ctrl[ids] = ctrl
        self.hip_ema[ids] = self.walk_pose[[0, 6]]
        self.origin[ids] = torch.stack([x, y, ground], -1)
        # Physics.
        self.friction[ids] = self._u(n, *c.friction)
        fr = self.m_friction[ids]
        fr[:, self.foot_geoms, 0] = self.friction[ids, None]
        self.m_friction[ids] = fr
        self.mass[ids] = self._u(n, *c.added_mass)
        mass = M.BATTERY_MASS + self.mass[ids]
        self.m_mass[ids, self.battery] = mass
        x2, y2, z2 = (h * h for h in M.BATTERY_HALF)
        k = mass / 3.0
        self.m_inertia[ids, self.battery] = torch.stack([k * (y2 + z2), k * (x2 + z2),
                                                         k * (x2 + y2)], -1)
        kp = self._u(n, *c.kp_scale)
        kd = self._u(n, *c.kd_scale)
        self.kp_scale[ids] = kp
        g = self.base_gain[None].repeat(n, 1, 1)
        b = self.base_bias[None].repeat(n, 1, 1)
        g[:, :, 0] *= kp[:, None]
        b[:, :, 1] *= kp[:, None]
        b[:, :, 2] *= kd[:, None]
        self.m_gain[ids] = g
        self.m_bias[ids] = b
        # Bookkeeping.
        self.last_action[ids] = 0.0
        self.last_dq[ids] = 0.0
        self.step_count[ids] = 0
        self.track_err[ids] = 0.0
        self.ep_return[ids] = 0.0
        self.air_time[ids] = 0.0
        self._resample_commands(ids)
        self.push_at[ids] = (self._u(n, *c.push_s) / self.dt).long()

    # --- the robot now ---------------------------------------------------------------------------

    def _state(self):
        q = self.qpos
        v = self.qvel
        R = quat_to_mat(q[:, 3:7])
        st = {}
        st["pos"] = q[:, :3]
        st["R"] = R
        st["v_world"] = v[:, :3]
        st["w_body"] = v[:, 3:6]
        st["g_body"] = -R[:, 2, :]
        heading = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        st["heading"] = heading
        ch, sh = torch.cos(heading), torch.sin(heading)
        vx = ch * v[:, 0] + sh * v[:, 1]
        vy = -sh * v[:, 0] + ch * v[:, 1]
        wz = (R[:, 2, :] * v[:, 3:6]).sum(-1)
        st["v_head"] = torch.stack([vx, vy, wz], -1)
        st["v_body"] = torch.einsum("nji,nj->ni", R, v[:, :3])
        st["q"] = q[:, self.qadr]
        st["dq"] = v[:, self.vadr]
        lf = self.s("left_foot_pos")
        rf = self.s("right_foot_pos")
        st["feet"] = torch.stack([lf, rf], 1)  # (N, 2, 3)
        st["feet_vel"] = torch.stack([self.s("left_foot_vel"), self.s("right_foot_vel")], 1)
        st["feet_ground"] = self.grid.height(st["feet"][..., 0], st["feet"][..., 1])
        st["feet_h"] = st["feet"][..., 2] - st["feet_ground"]
        lc = self.s("left_ankle_roll_link_contact")
        rc = self.s("right_ankle_roll_link_contact")
        force = -torch.stack([lc[:, 1:4], rc[:, 1:4]], 1)  # on the foot, world axes
        st["feet_force"] = force
        st["contact"] = force[..., 2] > 1.0
        ground = self.grid.height(q[:, 0], q[:, 1])
        st["ground"] = ground
        st["height"] = q[:, 2] - (ground + st["feet_ground"].sum(-1)) / 3.0
        st["tau"] = self.sens[:, self._sadr["left_hip_pitch_joint_frc"][0]:][:, :M.NJ]
        fall = torch.zeros_like(ground, dtype=torch.bool)
        for b in M.FALL_BODIES:
            fall |= self.s(f"{b}_contact")[:, 0] > 0
        st["fall_contact"] = fall
        # The ground's slope under the pelvis (central differences over 0.3 m).
        e = 0.3
        gx = (self.grid.height(q[:, 0] + e, q[:, 1]) - self.grid.height(q[:, 0] - e, q[:, 1])) / (2 * e)
        gy = (self.grid.height(q[:, 0], q[:, 1] + e) - self.grid.height(q[:, 0], q[:, 1] - e)) / (2 * e)
        st["slope"] = torch.stack([gx, gy], -1)
        return st

    def _phase(self):
        t = (self.step_count + 1).float() * self.dt
        return torch.remainder(t, PERIOD) / PERIOD

    def _obs(self, st, noise: bool):
        ph = self._phase()
        o = torch.cat([
            st["w_body"] * 0.25,
            st["g_body"],
            self.cmd * torch.tensor([2.0, 2.0, 0.25], device=self.device),
            st["q"][:, :12] - self.leg_pose,
            st["dq"][:, :12] * 0.05,
            self.last_action[:, :12],
            torch.sin(2 * math.pi * ph)[:, None],
            torch.cos(2 * math.pi * ph)[:, None],
        ] + ([
            st["q"][:, ARM_IDX] - self.act_pose[12:],
            st["dq"][:, ARM_IDX] * 0.05,
            self.last_action[:, 12:],
        ] if self.arms else []), -1)
        if noise:
            scale = torch.zeros(self.num_obs, device=self.device)
            scale[0:3] = 0.2 * 0.25
            scale[3:6] = 0.05
            scale[9:21] = 0.01
            scale[21:33] = 1.5 * 0.05
            if self.arms:
                scale[47:53] = 0.01
                scale[53:59] = 1.5 * 0.05
            o = o + (2 * torch.rand(o.shape, device=self.device, generator=self.gen) - 1) * scale
        return o

    def _priv(self, st, obs_clean):
        R = st["R"]
        h = st["heading"]
        ch, sh = torch.cos(h)[:, None], torch.sin(h)[:, None]
        sx = st["pos"][:, 0:1] + ch * self.scan[None, :, 0] - sh * self.scan[None, :, 1]
        sy = st["pos"][:, 1:2] + sh * self.scan[None, :, 0] + ch * self.scan[None, :, 1]
        scan = (st["pos"][:, 2:3] - self.grid.height(sx, sy) - STAND_HEIGHT).clamp(-1.0, 1.0)
        return torch.cat([
            obs_clean,
            st["v_body"] * 2.0,
            (st["height"] - STAND_HEIGHT)[:, None],
            st["feet_force"][..., 2] / 200.0,
            st["feet_h"],
            (st["feet_vel"].reshape(-1, 6)) * 0.5,
            torch.stack([self.friction, self.mass / 2.0, self.kp_scale - 1.0,
                         (self.level.float() / 10.0)], -1),
            scan,
        ], -1)

    # --- rewards -------------------------------------------------------------------------------

    def _rewards(self, st, actions):
        c = self.cfg.rewards
        dt = self.dt
        v = st["v_head"]
        cmd = self.cmd
        r = {}
        err_xy = ((cmd[:, :2] - v[:, :2]) ** 2).sum(-1)
        r["tracking_lin_vel"] = torch.exp(-err_xy / c.tracking_sigma)
        r["tracking_ang_vel"] = torch.exp(-((cmd[:, 2] - v[:, 2]) ** 2) / c.tracking_sigma)
        # Vertical speed beyond what walking along the slope gives.
        vz_ground = (st["slope"] * st["v_world"][:, :2]).sum(-1)
        r["lin_vel_z"] = (st["v_world"][:, 2] - vz_ground) ** 2
        r["ang_vel_xy"] = (st["w_body"][:, :2] ** 2).sum(-1)
        r["orientation"] = (st["g_body"][:, :2] ** 2).sum(-1)
        r["base_height"] = (st["height"] - c.base_height_target) ** 2
        dq = st["dq"][:, self.act_joints]
        r["dof_acc"] = (((dq - self.last_dq) / dt) ** 2).sum(-1)
        r["dof_vel"] = (dq ** 2).sum(-1)
        r["action_rate"] = ((actions - self.last_action) ** 2).sum(-1)
        q = st["q"][:, :12]
        r["dof_pos_limits"] = ((self.soft_lo - q).clamp(min=0) + (q - self.soft_hi).clamp(min=0)).sum(-1)
        r["alive"] = torch.ones_like(err_xy)
        r["hip_pos"] = (q[:, [1, 2, 7, 8]] ** 2).sum(-1)
        contact = st["contact"]
        r["contact_no_vel"] = ((st["feet_vel"] ** 2).sum(-1) * contact).sum(-1)
        r["feet_swing_height"] = (((st["feet_h"] - c.swing_height_target) ** 2) * ~contact).sum(-1)
        ph = self._phase()
        leg_phase = torch.stack([ph, torch.remainder(ph + 0.5, 1.0)], -1)
        stance = leg_phase < STANCE
        r["contact"] = (contact == stance).float().sum(-1)
        tau = st["tau"][:, self.act_joints]
        r["torques"] = (tau ** 2).sum(-1)
        r["power"] = (tau * dq).clamp(min=0).sum(-1)
        f = st["feet_force"]
        r["stumble"] = ((f[..., :2].norm(dim=-1) > 4 * f[..., 2].abs()) & (f[..., :2].norm(dim=-1) > 20)).any(-1).float()
        if self.arms:
            # Each arm against its own leg: the shoulder's pitch minus ARM_SWING times the hip's
            # about its running mean (a leg back, its arm forward).
            hip = st["q"][:, [0, 6]]
            a = min(1.0, dt / ARM_EMA)
            self.hip_ema = self.hip_ema + a * (hip - self.hip_ema)
            arm = st["q"][:, ARM_IDX]
            ref = self.act_pose[12:][[0, 3]] - ARM_SWING * (hip - self.hip_ema)
            r["arm_swing"] = torch.exp(-((arm[:, [0, 3]] - ref) ** 2).sum(-1) / c.arm_swing_sigma)
            rest = arm[:, [1, 2, 4, 5]] - self.act_pose[12:][[1, 2, 4, 5]]
            r["arm_pose"] = torch.exp(-(rest ** 2).sum(-1) / c.arm_pose_sigma)
        total = torch.zeros_like(err_xy)
        for k, val in r.items():
            total += getattr(c, k) * dt * val
        return total, r, err_xy

    # --- stepping -------------------------------------------------------------------------------

    def observe(self):
        st = self._state()
        obs_clean = self._obs(st, noise=False)
        obs = self._obs(st, noise=self.cfg.obs_noise) if self.cfg.obs_noise else obs_clean
        priv = self._priv(st, obs_clean)
        # A world gone bad is reset at once; until then nothing it shows may be NaN.
        return (torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100),
                torch.nan_to_num(priv, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100))

    def step(self, actions: torch.Tensor):
        c = self.cfg
        actions = actions.clamp(-100.0, 100.0)
        targets = self.walk_pose[None, :].repeat(self.N, 1)
        targets[:, self.act_joints] = self.act_pose + 0.25 * actions
        ctrl = torch.empty_like(self.ctrl)
        ctrl[:, self.act_idx] = targets
        self.ctrl.copy_(ctrl)
        torch.cuda.synchronize(self.device)
        wp.capture_launch(self.graph)
        wp.synchronize()
        self.step_count += 1

        st = self._state()
        rew, terms, err_xy = self._rewards(st, actions)
        # Ends: a fall (a body other than a foot on the ground, the torso past 60 degrees, the
        # pelvis low), a non-finite state, or the episode's time.
        bad = ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
        tilt = st["g_body"][:, 2] > -0.5
        low = st["height"] < 0.45
        fell = st["fall_contact"] | tilt | low | bad
        timeout = self.step_count >= self.max_steps
        rew = torch.where(fell, rew + c.rewards.termination, rew)
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
        done = fell | timeout
        self.ep_return += rew
        self.track_err += err_xy.sqrt()

        # Pushes and new commands.
        push = self.step_count == self.push_at
        if push.any():
            ids = push.nonzero().squeeze(-1)
            self.qvel[ids, :2] += self._u((len(ids), 2), -c.push_v, c.push_v)
            self.push_at[ids] += (self._u(len(ids), *c.push_s) / self.dt).long()
        res = self.step_count >= self.resample_at
        if res.any():
            self._resample_commands(res.nonzero().squeeze(-1))

        self.last_action = actions.clone()
        self.last_dq = st["dq"][:, self.act_joints].clone()

        # Episode ends: statistics, curriculum, reset.
        info = {}
        if done.any():
            ids = done.nonzero().squeeze(-1)
            mean_err = self.track_err[ids] / self.step_count[ids].clamp(min=1).float()
            info["ep_len"] = self.step_count[ids].float().mean().item() * self.dt
            info["ep_return"] = self.ep_return[ids].mean().item()
            info["fell"] = fell[ids].float().mean().item()
            info["track_err"] = mean_err.mean().item()
            info["n_done"] = len(ids)
            nf = max(1, int(fell[ids].sum()))
            info["why_contact"] = st["fall_contact"][ids].sum().item() / nf
            info["why_tilt"] = tilt[ids].sum().item() / nf
            info["why_low"] = low[ids].sum().item() / nf
            info["why_bad"] = bad[ids].sum().item() / nf
            if self.terrain and c.curriculum:
                up = timeout[ids] & ~fell[ids] & (mean_err < 0.25)
                down = fell[ids] | (mean_err > 0.5)
                lvl = self.level[ids] + up.long() - (down & ~up).long()
                lvl = lvl.clamp(min=0)
                beyond = lvl >= self.n_levels
                lvl[beyond] = torch.randint(0, self.n_levels, (int(beyond.sum()),),
                                            device=self.device, generator=self.gen)
                self.level[ids] = lvl
                self.kind[ids] = torch.randint(0, self.n_kinds, (len(ids),), device=self.device,
                                               generator=self.gen)
            self.reset_idx(ids)
        if self.terrain:
            info["level"] = self.level.float().mean().item()
        obs, priv = self.observe()
        return obs, priv, rew, done, timeout & ~fell, info, terms
