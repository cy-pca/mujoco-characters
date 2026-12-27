"""The G1 getting up after a fall, N worlds at once on the GPU (MuJoCo Warp).

Each episode starts from a fallen G1: on its back, front or side, sitting, kneeling, in a heap,
taken from a bank of falls made at the start (robots dropped in random poses and orientations, and
standing robots pushed over hard, then left to come to rest). A few start standing, so that a
standing robot learns to stay up. The ground is flat (the model's floor plane, as libcvc gives a
flat world) and every collision geom's friction is drawn per world from ice to rubber (libcvc's
ground friction applies to each geom by the cell under it).

The actor drives 23 joints (the legs, the waist, and each arm's shoulder and elbow; the wrists
hold 0) with libcvc's walking servos, so libcvc runs it on the same robot:

- every 20 ms it observes 75 numbers: the pelvis's spin x 0.25 (pelvis axes), gravity in pelvis
  axes, the 23 joints' angles less the stand pose, their speeds x 0.05, and its last action;
- its 23 actions x 0.5 plus the stand pose are those joints' targets; then 10 MuJoCo steps of 2 ms.

Rewards: the pelvis's height and the torso's uprightness all the way up; with the torso upright,
the legs nearing their stand pose (a broad kernel, else a squat feels no pull to stand); then,
standing, the stand pose, stillness and both feet down. Costs for each of the pelvis, torso,
knees and hips on the ground (else it learns to kneel upright, a rest it does not leave), the
pelvis's speed (no bouncing, no shuffling about), torque, power, joint speed and acceleration,
the action's rate and the joints' limits. While the robots learn, a crane lifts at the torso: a share of the robot's weight (the
assist) while the pelvis is under 0.45 m, fading to nothing at the standing height, so that there
is no height where the lift stops short (a robot taught with one learns to bounce on it). The
share falls as more of them get up, to 0.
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
from .env import STAND_HEIGHT, quat_to_mat

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
GETUP_JOINTS = (M.LEG_JOINTS + M.WAIST_JOINTS
                + [f"{s}_{j}_joint" for s in ("left", "right") for j in ARM])
GETUP_IDX = [M.G1_JOINTS.index(j) for j in GETUP_JOINTS]
ACTION_SCALE = 0.5
STAND_H = 0.70  # pelvis height counted as standing
STAND_UP = 0.9  # torso's z axis's z counted as upright
CRANE_FULL = 0.45  # pelvis height under which the crane lifts its whole share


@dataclass
class GetUpRewards:
    height: float = 4.0
    upright: float = 2.0
    stand_pose: float = 2.0
    legs_straight: float = 2.0  # torso upright: legs toward their stand pose (broad, so a squat
    # feels the pull)
    stand_still: float = 1.0
    feet_down: float = 1.0
    vz: float = -1.0
    v_xy: float = -0.5  # no shuffling about
    body_contact: float = -1.0  # per body of FALL_BODIES on the ground: kneeling is no rest
    torques: float = -2e-6
    power: float = -1e-4
    dof_vel: float = -1e-4
    dof_acc: float = -1e-7
    action_rate: float = -0.02
    dof_pos_limits: float = -2.0
    soft_dof_limit: float = 0.95
    pose_sigma: float = 0.5
    legs_sigma: float = 2.0
    still_sigma: float = 0.25


@dataclass
class GetUpCfg:
    num_envs: int = 2048
    episode_s: float = 10.0
    stand_fraction: float = 0.1  # episodes that start standing
    bank_rounds: int = 4  # falls in the bank: rounds x num_envs (half dropped, half pushed)
    friction: tuple = (0.1, 1.25)
    added_mass: tuple = (-1.0, 2.0)
    kp_scale: tuple = (0.9, 1.1)
    kd_scale: tuple = (0.8, 1.2)
    joint_noise: float = 0.1
    obs_noise: bool = True
    # The crane: a share of m g up at the torso while the pelvis is below STAND_H.
    assist: float = 0.5
    assist_max: float = 0.6
    assist_down: float = 0.02  # per batch of episodes with success above assist_hi
    assist_up: float = 0.01  # per batch with success below assist_lo
    assist_batch: int = 512  # fallen robots' episodes per batch (they end a few each period)
    assist_hi: float = 0.7
    assist_lo: float = 0.3
    rewards: GetUpRewards = field(default_factory=GetUpRewards)
    seed: int = 0
    # Per world. Flailing on the floor makes at most 21 contacts and 84 constraint rows (64 worlds,
    # 400 periods of random actions); these leave three times that.
    nconmax: int = 64
    njmax: int = 256


class GetUpEnv:
    num_obs = 75
    num_actions = len(GETUP_IDX)  # 23

    def __init__(self, cfg: GetUpCfg, menagerie, device: str = "cuda:0"):
        self.cfg = cfg
        self.device = dev = torch.device(device)
        self.N = N = cfg.num_envs
        self.dt = M.CONTROL_DT
        self.max_steps = int(round(cfg.episode_s / self.dt))
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(cfg.seed)

        self.robot = r = M.build(menagerie, None)
        m = r.model
        # Every robot collision geom takes its own friction against the floor (priority).
        self.col_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] != 0
                                   and (m.geom_contype[g] or m.geom_conaffinity[g])])
        m.geom_priority[self.col_geoms] = 1
        self.total_mass = M.total_mass(m)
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
        self.qpos = t(self.dw.qpos)
        self.qvel = t(self.dw.qvel)
        self.ctrl = t(self.dw.ctrl)
        self.sens = t(self.dw.sensordata)
        self.qacc_ws = t(self.dw.qacc_warmstart)
        self.time = t(self.dw.time)
        self.xquat = t(self.dw.xquat)
        self.xfrc = t(self.dw.xfrc_applied)
        self.nefc = t(self.dw.nefc)  # constraint rows per world, to watch against njmax
        self.qadr = torch.tensor(r.qpos, device=dev)
        self.vadr = torch.tensor(r.qvel, device=dev)
        self.act_idx = torch.tensor(r.act, device=dev)
        self.idx = torch.tensor(GETUP_IDX, device=dev)
        self.pose = torch.tensor(M.POSE, dtype=torch.float32, device=dev)
        self.gpose = self.pose[self.idx]
        lo = torch.tensor([m.jnt_range[m.joint(n).id][0] for n in M.G1_JOINTS], device=dev)
        hi = torch.tensor([m.jnt_range[m.joint(n).id][1] for n in M.G1_JOINTS], device=dev)
        self.lo, self.hi = lo.float(), hi.float()
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        k = cfg.rewards.soft_dof_limit
        self.soft_lo = (mid - k * half)[self.idx].float()
        self.soft_hi = (mid + k * half)[self.idx].float()
        self._sadr = dict(r.sens)
        self.torso = m.body("torso_link").id

        f32 = dict(dtype=torch.float32, device=dev)
        self.last_action = torch.zeros(N, self.num_actions, **f32)
        self.last_dq = torch.zeros(N, self.num_actions, **f32)
        self.step_count = torch.zeros(N, dtype=torch.long, device=dev)
        self.friction = torch.zeros(N, **f32)
        self.mass = torch.zeros(N, **f32)
        self.kp_scale = torch.ones(N, **f32)
        self.ep_return = torch.zeros(N, **f32)
        self.stood_at = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.started_standing = torch.zeros(N, dtype=torch.bool, device=dev)
        self.assist = cfg.assist
        self._batch_n = 0  # fallen robots' episodes ended since the assist last moved
        self._batch_up = 0  # of them, up at the end
        self.num_priv = self.num_obs + 3 + 1 + 1 + 2 + len(M.FALL_BODIES) + 4
        self._capture()
        self.bank = self._make_bank()
        self.reset_idx(torch.arange(N, device=dev))
        # Spread the episodes' ends.
        self.step_count[:] = torch.randint(0, self.max_steps // 2, (N,), device=dev,
                                           generator=self.gen)

    # --- model batches -------------------------------------------------------------------------

    def _batch_model(self):
        N = self.N
        mw = self.mw

        def per_world(name):
            a = getattr(mw, name)
            n = a.numpy()
            setattr(mw, name, wp.array(np.repeat(n[:1], N, axis=0), dtype=a.dtype))
            return wp.to_torch(getattr(mw, name))

        self.m_friction = per_world("geom_friction")
        self.m_mass = per_world("body_mass")
        self.m_inertia = per_world("body_inertia")
        self.m_gain = per_world("actuator_gainprm")
        self.m_bias = per_world("actuator_biasprm")
        self.base_gain = self.m_gain[0].clone()
        self.base_bias = self.m_bias[0].clone()
        self.cgeoms = torch.tensor(self.col_geoms, device=self.device)
        self.battery = self.robot.model.body("battery").id

    def _capture(self):
        mjw.step(self.mw, self.dw)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(M.DECIMATION):
                mjw.step(self.mw, self.dw)
        self.graph = cap.graph

    def _launch(self):
        torch.cuda.synchronize(self.device)
        wp.capture_launch(self.graph)
        wp.synchronize()

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)

    def s(self, name):
        a, d = self._sadr[name]
        return self.sens[:, a:a + d]

    def _set_ctrl(self, targets):
        ctrl = torch.empty_like(self.ctrl)
        ctrl[:, self.act_idx] = targets
        self.ctrl.copy_(ctrl)

    # --- the bank of falls -----------------------------------------------------------------------

    def _make_bank(self):
        """Fallen robots at rest: per round, half the worlds dropped from 1.1 m in a random
        orientation and pose, half standing and pushed over at 1.5 to 3.5 m/s; 2 s with random
        joint targets held, then 1.5 s with the stand pose's."""
        N, dev = self.N, self.device
        states = []
        self.xfrc.zero_()
        for rnd in range(self.cfg.bank_rounds):
            q = torch.zeros_like(self.qpos)
            v = torch.zeros_like(self.qvel)
            drop = torch.arange(N, device=dev) < N // 2
            quat = torch.randn(N, 4, device=dev, generator=self.gen)
            quat = quat / quat.norm(dim=-1, keepdim=True)
            yaw = self._u(N, -math.pi, math.pi)
            upright = torch.stack([torch.cos(0.5 * yaw), torch.zeros_like(yaw),
                                   torch.zeros_like(yaw), torch.sin(0.5 * yaw)], -1)
            q[:, 3:7] = torch.where(drop[:, None], quat, upright)
            q[:, 2] = torch.where(drop, torch.full_like(yaw, 1.1), torch.full_like(yaw, STAND_HEIGHT + 0.003))
            u = torch.rand(N, M.NJ, device=dev, generator=self.gen)
            jq = self.lo + u * (self.hi - self.lo)
            # Dropped: half-way between the pose and a random angle; pushed: the stand pose.
            jq = torch.where(drop[:, None], 0.5 * (self.pose + jq), self.pose.expand(N, -1))
            q[:, self.qadr] = jq
            ang = self._u(N, -math.pi, math.pi)
            speed = self._u(N, 1.5, 3.5)
            v[:, 0] = torch.where(drop, 0.0, speed * torch.cos(ang))
            v[:, 1] = torch.where(drop, 0.0, speed * torch.sin(ang))
            self.qpos.copy_(q)
            self.qvel.copy_(v)
            self.qacc_ws.zero_()
            tgt = self.lo + torch.rand(N, M.NJ, device=dev, generator=self.gen) * (self.hi - self.lo)
            tgt = 0.5 * (self.pose + tgt)
            self._set_ctrl(tgt)
            for _ in range(100):
                self._launch()
            self._set_ctrl(self.pose.expand(N, -1))
            for _ in range(75):
                self._launch()
            ok = torch.isfinite(self.qpos).all(-1) & torch.isfinite(self.qvel).all(-1)
            ok &= self.qpos[:, 2] < 0.55
            states.append(self.qpos[ok].clone())
            print(f"getup bank round {rnd}: {int(ok.sum())} falls of {N}", flush=True)
        return torch.cat(states)

    # --- resets ---------------------------------------------------------------------------------

    def reset_idx(self, ids):
        if len(ids) == 0:
            return
        c = self.cfg
        n = len(ids)
        dev = self.device
        pick = torch.randint(0, len(self.bank), (n,), device=dev, generator=self.gen)
        q = self.bank[pick].clone()
        q[:, 0:2] = 0.0
        q[:, self.qadr] += self._u((n, M.NJ), -c.joint_noise, c.joint_noise)
        q[:, self.qadr] = torch.minimum(torch.maximum(q[:, self.qadr], self.lo), self.hi)
        # Some start standing.
        stand = torch.rand(n, device=dev, generator=self.gen) < c.stand_fraction
        if stand.any():
            k = int(stand.sum())
            yaw = self._u(k, -math.pi, math.pi)
            qs = torch.zeros(k, q.shape[1], device=dev)
            qs[:, 2] = STAND_HEIGHT + 0.003
            qs[:, 3] = torch.cos(0.5 * yaw)
            qs[:, 6] = torch.sin(0.5 * yaw)
            qs[:, self.qadr] = self.pose
            q[stand] = qs
        self.started_standing[ids] = stand
        self.qpos[ids] = q
        self.qvel[ids] = 0.0
        self.qacc_ws[ids] = 0.0
        self.time[ids] = 0.0
        tg = self.qpos[ids][:, self.qadr]  # hold where it lies
        ctrl = torch.empty(n, self.ctrl.shape[1], device=dev)
        ctrl[:, self.act_idx] = tg
        self.ctrl[ids] = ctrl
        # Physics.
        self.friction[ids] = self._u(n, *c.friction)
        fr = self.m_friction[ids]
        fr[:, self.cgeoms, 0] = self.friction[ids, None]
        self.m_friction[ids] = fr
        self.mass[ids] = self._u(n, *c.added_mass)
        mass = M.BATTERY_MASS + self.mass[ids]
        self.m_mass[ids, self.battery] = mass
        x2, y2, z2 = (h * h for h in M.BATTERY_HALF)
        k3 = mass / 3.0
        self.m_inertia[ids, self.battery] = torch.stack([k3 * (y2 + z2), k3 * (x2 + z2),
                                                         k3 * (x2 + y2)], -1)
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
        self.last_action[ids] = (q[:, self.qadr][:, self.idx] - self.gpose) / ACTION_SCALE
        self.last_dq[ids] = 0.0
        self.step_count[ids] = 0
        self.ep_return[ids] = 0.0
        self.stood_at[ids] = -1

    # --- the robot now ---------------------------------------------------------------------------

    def _state(self):
        q, v = self.qpos, self.qvel
        R = quat_to_mat(q[:, 3:7])
        st = dict(pos=q[:, :3], R=R, v_world=v[:, :3], w_body=v[:, 3:6], g_body=-R[:, 2, :])
        st["v_body"] = torch.einsum("nji,nj->ni", R, v[:, :3])
        st["q"] = q[:, self.qadr]
        st["dq"] = v[:, self.vadr]
        tq = self.xquat[:, self.torso]
        st["torso_up"] = 1.0 - 2.0 * (tq[:, 1] ** 2 + tq[:, 2] ** 2)
        st["height"] = q[:, 2]
        lc = self.s("left_ankle_roll_link_contact")
        rc = self.s("right_ankle_roll_link_contact")
        st["feet_fz"] = -torch.stack([lc[:, 3], rc[:, 3]], 1)
        st["fall_contacts"] = torch.stack([self.s(f"{b}_contact")[:, 0] > 0
                                           for b in M.FALL_BODIES], 1).float()
        st["tau"] = self.sens[:, self._sadr["left_hip_pitch_joint_frc"][0]:][:, :M.NJ]
        st["standing"] = (st["height"] > STAND_H) & (st["torso_up"] > STAND_UP)
        return st

    def _obs(self, st, noise):
        o = torch.cat([
            st["w_body"] * 0.25,
            st["g_body"],
            st["q"][:, self.idx] - self.gpose,
            st["dq"][:, self.idx] * 0.05,
            self.last_action,
        ], -1)
        if noise:
            scale = torch.zeros(self.num_obs, device=self.device)
            scale[0:3] = 0.2 * 0.25
            scale[3:6] = 0.05
            scale[6:29] = 0.01
            scale[29:52] = 1.5 * 0.05
            o = o + (2 * torch.rand(o.shape, device=self.device, generator=self.gen) - 1) * scale
        return o

    def _priv(self, st, obs_clean):
        return torch.cat([
            obs_clean,
            st["v_body"] * 2.0,
            (st["height"] - STAND_HEIGHT)[:, None],
            st["torso_up"][:, None],
            st["feet_fz"] / 200.0,
            st["fall_contacts"],
            torch.stack([self.friction, self.mass / 2.0, self.kp_scale - 1.0,
                         torch.full_like(self.friction, self.assist)], -1),
        ], -1)

    def _rewards(self, st, actions):
        c = self.cfg.rewards
        dt = self.dt
        r = {}
        h = st["height"]
        r["height"] = ((h - 0.15) / (0.75 - 0.15)).clamp(0.0, 1.0)
        r["upright"] = 0.5 * (1.0 + st["torso_up"])
        stand = st["standing"].float()
        dqp = st["q"][:, self.idx] - self.gpose
        r["stand_pose"] = stand * torch.exp(-(dqp ** 2).sum(-1) / c.pose_sigma)
        upright = (st["torso_up"] > STAND_UP).float()
        r["legs_straight"] = upright * torch.exp(-(dqp[:, :12] ** 2).sum(-1) / c.legs_sigma)
        speed = (st["v_world"] ** 2).sum(-1) + (st["w_body"] ** 2).sum(-1)
        r["stand_still"] = stand * torch.exp(-speed / c.still_sigma)
        r["feet_down"] = stand * (st["feet_fz"] > 20.0).all(-1).float()
        r["vz"] = st["v_world"][:, 2] ** 2
        r["v_xy"] = (st["v_world"][:, :2] ** 2).sum(-1)
        r["body_contact"] = st["fall_contacts"].sum(-1)
        dq = st["dq"][:, self.idx]
        tau = st["tau"][:, self.idx]
        r["torques"] = (tau ** 2).sum(-1)
        r["power"] = (tau * dq).clamp(min=0).sum(-1)
        r["dof_vel"] = (dq ** 2).sum(-1)
        r["dof_acc"] = (((dq - self.last_dq) / dt) ** 2).sum(-1)
        r["action_rate"] = ((actions - self.last_action) ** 2).sum(-1)
        q = st["q"][:, self.idx]
        r["dof_pos_limits"] = ((self.soft_lo - q).clamp(min=0) + (q - self.soft_hi).clamp(min=0)).sum(-1)
        total = torch.zeros_like(h)
        for k, val in r.items():
            total += getattr(c, k) * dt * val
        return total, r

    # --- stepping -------------------------------------------------------------------------------

    def observe(self):
        st = self._state()
        obs_clean = self._obs(st, noise=False)
        obs = self._obs(st, noise=True) if self.cfg.obs_noise else obs_clean
        priv = self._priv(st, obs_clean)
        return (torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100),
                torch.nan_to_num(priv, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100))

    def step(self, actions):
        c = self.cfg
        actions = actions.clamp(-100.0, 100.0)
        targets = self.pose[None, :].repeat(self.N, 1)
        targets[:, self.idx] = self.gpose + ACTION_SCALE * actions
        self._set_ctrl(targets)
        # The crane: up at the torso, its whole share while the pelvis is low, fading to nothing
        # at the standing height.
        lift = ((STAND_HEIGHT - self.qpos[:, 2]) / (STAND_HEIGHT - CRANE_FULL)).clamp(0.0, 1.0)
        self.xfrc[:, self.torso, 2] = self.assist * self.total_mass * 9.81 * lift
        self._launch()
        self.step_count += 1

        st = self._state()
        rew, terms = self._rewards(st, actions)
        bad = ~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
        timeout = self.step_count >= self.max_steps
        done = timeout | bad
        self.ep_return += rew
        newly = st["standing"] & (self.stood_at < 0)
        self.stood_at = torch.where(newly, self.step_count, self.stood_at)
        self.last_action = actions.clone()
        self.last_dq = st["dq"][:, self.idx].clone()

        info = {}
        if done.any():
            ids = done.nonzero().squeeze(-1)
            fallen = ~self.started_standing[ids]
            speed = (st["v_world"][ids] ** 2).sum(-1).sqrt()
            up = st["standing"][ids] & (speed < 0.3)
            info["n_done"] = len(ids)
            info["ep_return"] = self.ep_return[ids].mean().item()
            info["success"] = up[fallen].float().mean().item() if fallen.any() else 0.0
            info["stood"] = (self.stood_at[ids][fallen] >= 0).float().mean().item() if fallen.any() else 0.0
            t_up = self.stood_at[ids][fallen]
            t_up = t_up[t_up >= 0]
            info["t_stand"] = t_up.float().mean().item() * self.dt if len(t_up) else 0.0
            info["stay"] = up[~fallen].float().mean().item() if (~fallen).any() else 1.0
            info["bad"] = bad[ids].float().mean().item()
            info["efc_max"] = int(self.nefc.max().item())
            # The crane's share follows how many of the fallen got up, over batches of episodes.
            self._batch_n += int(fallen.sum())
            self._batch_up += int(up[fallen].sum())
            if self._batch_n >= c.assist_batch:
                s = self._batch_up / self._batch_n
                if s > c.assist_hi:
                    self.assist = max(0.0, self.assist - c.assist_down)
                elif s < c.assist_lo:
                    self.assist = min(c.assist_max, self.assist + c.assist_up)
                self._batch_n = self._batch_up = 0
            self.reset_idx(ids)
        info["assist"] = self.assist
        obs, priv = self.observe()
        return obs, priv, rew, done, timeout & ~bad, info, terms
