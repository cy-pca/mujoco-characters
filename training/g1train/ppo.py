"""Recurrent PPO with an actor libcvc can run and a privileged critic.

The actor is unitree_rl_gym's G1 network, which cvc::physics::g1_walk_policy evaluates: an LSTM
(one layer, 64 units, PyTorch's gates i, f, g, o) over the 47 observations, then Linear(64, 32),
ELU, Linear(32, n_actions). Its action is the Gaussian's mean; a learned log-std per action
explores. It can start from the pretrained weights (mjchar's g1_rlgym.npz).

The critic is an MLP on the privileged observations (normalized by running statistics); it is not
exported.

Updates use whole rollout segments: each minibatch is a set of worlds' full segments, and the
actor's LSTM is run again over them from the state it had at the segment's start, its memory
cleared where an episode ended, as it was while acting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def reset_memory(hc, done):
    """The LSTM's state with the worlds that ended cleared (where, not a product: a world whose
    memory went NaN must still come back clean)."""
    m = done[None, :, None]
    return (torch.where(m, torch.zeros_like(hc[0]), hc[0]),
            torch.where(m, torch.zeros_like(hc[1]), hc[1]))


class Actor(nn.Module):
    def __init__(self, n_obs=47, n_act=12, units=64, hidden=32, init_std=0.5):
        super().__init__()
        self.units = units
        self.lstm = nn.LSTM(n_obs, units)
        self.mlp = nn.Sequential(nn.Linear(units, hidden), nn.ELU(), nn.Linear(hidden, n_act))
        self.log_std = nn.Parameter(torch.full((n_act,), math.log(init_std)))

    def initial(self, n, device):
        z = torch.zeros(1, n, self.units, device=device)
        return (z, z.clone())

    def step(self, obs, hc):
        out, hc = self.lstm(obs[None], hc)
        return self.mlp(out[0]), hc

    def sequence(self, obs, hc, dones):
        """OBS (T, B, n_obs) from state HC; DONES (T, B) clear the memory after step t."""
        means = []
        for t in range(obs.shape[0]):
            if t > 0:
                hc = reset_memory(hc, dones[t - 1])
            m, hc = self.step(obs[t], hc)
            means.append(m)
        return torch.stack(means)

    def load_npz(self, path):
        """Weights in mjchar's / libcvc's layout: lstm.wi (in, 4u), lstm.wh (u, 4u), lstm.b (the
        sum of PyTorch's two biases), layer0.w (u, h), layer0.b, layer1.w (h, a), layer1.b.

        A network with fewer inputs or actions than this one fills the first of them; the rest
        start at zero (so an arm-swinging actor starts as the walking one, its arms held)."""
        z = np.load(path)
        t = lambda k: torch.tensor(z[k], dtype=torch.float32)
        with torch.no_grad():
            wi = t("lstm.wi").T  # (4u, in)
            self.lstm.weight_ih_l0.zero_()
            self.lstm.weight_ih_l0[:, :wi.shape[1]].copy_(wi)
            self.lstm.weight_hh_l0.copy_(t("lstm.wh").T)
            self.lstm.bias_ih_l0.copy_(t("lstm.b"))
            self.lstm.bias_hh_l0.zero_()
            self.mlp[0].weight.copy_(t("layer0.w").T)
            self.mlp[0].bias.copy_(t("layer0.b"))
            w1, b1 = t("layer1.w").T, t("layer1.b")  # (a, h)
            self.mlp[2].weight.zero_()
            self.mlp[2].bias.zero_()
            self.mlp[2].weight[:w1.shape[0]].copy_(w1)
            self.mlp[2].bias[:b1.shape[0]].copy_(b1)

    def export_npz(self, path, **meta):
        with torch.no_grad():
            a = {
                "lstm.wi": self.lstm.weight_ih_l0.T.cpu().numpy().astype(np.float32),
                "lstm.wh": self.lstm.weight_hh_l0.T.cpu().numpy().astype(np.float32),
                "lstm.b": (self.lstm.bias_ih_l0 + self.lstm.bias_hh_l0).cpu().numpy().astype(np.float32),
                "layer0.w": self.mlp[0].weight.T.cpu().numpy().astype(np.float32),
                "layer0.b": self.mlp[0].bias.cpu().numpy().astype(np.float32),
                "layer1.w": self.mlp[2].weight.T.cpu().numpy().astype(np.float32),
                "layer1.b": self.mlp[2].bias.cpu().numpy().astype(np.float32),
            }
        for k, v in meta.items():
            a[f"meta.{k}"] = np.array(v)
        np.savez(path, **a)


class Normalizer(nn.Module):
    def __init__(self, n, eps=1e-2, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(eps))
        self.clip = clip

    def update(self, x):
        b = x.shape[0]
        m = x.mean(0)
        v = x.var(0, unbiased=False)
        tot = self.count + b
        d = m - self.mean
        self.mean += d * b / tot
        self.var = (self.var * self.count + v * b + d * d * self.count * b / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


class Critic(nn.Module):
    def __init__(self, n_priv, hidden=(512, 256, 128)):
        super().__init__()
        self.norm = Normalizer(n_priv)
        layers, n = [], n_priv
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ELU()]
            n = h
        layers.append(nn.Linear(n, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(-1)


@dataclass
class PPOCfg:
    steps: int = 24
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.005
    lr: float = 3e-4
    lr_min: float = 1e-5
    lr_max: float = 1e-3
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    init_std: float = 0.5
    min_std: float = 0.05
    units: int = 64  # the actor's LSTM
    hidden: int = 32  # its ELU layer


class PPO:
    def __init__(self, n_obs, n_priv, n_act, n_envs, cfg: PPOCfg, device):
        self.cfg = cfg
        self.device = device
        self.actor = Actor(n_obs, n_act, cfg.units, cfg.hidden, init_std=cfg.init_std).to(device)
        self.critic = Critic(n_priv).to(device)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()),
                                    lr=cfg.lr)
        self.lr = cfg.lr
        self.N = n_envs
        T = cfg.steps
        f = dict(device=device)
        self.obs = torch.zeros(T, n_envs, n_obs, **f)
        self.priv = torch.zeros(T, n_envs, n_priv, **f)
        self.act = torch.zeros(T, n_envs, n_act, **f)
        self.logp = torch.zeros(T, n_envs, **f)
        self.mean = torch.zeros(T, n_envs, n_act, **f)
        self.val = torch.zeros(T, n_envs, **f)
        self.rew = torch.zeros(T, n_envs, **f)
        self.done = torch.zeros(T, n_envs, dtype=torch.bool, **f)
        self.hc = self.actor.initial(n_envs, device)
        self.hc0 = None
        self.t = 0
        self.actor_frozen = False

    def std(self):
        return self.actor.log_std.exp().clamp(min=self.cfg.min_std)

    @torch.no_grad()
    def act_step(self, obs, priv):
        if self.t == 0:
            self.hc0 = (self.hc[0].clone(), self.hc[1].clone())
            self.old_std = self.std().detach().clone()
        mean, self.hc = self.actor.step(obs, self.hc)
        std = self.std()
        a = mean + std * torch.randn_like(mean)
        logp = (-0.5 * ((a - mean) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)).sum(-1)
        t = self.t
        self.obs[t] = obs
        self.priv[t] = priv
        self.act[t] = a
        self.mean[t] = mean
        self.logp[t] = logp
        self.val[t] = self.critic(priv)
        return a

    @torch.no_grad()
    def record(self, rew, done, timeout):
        t = self.t
        # Bootstrap through a time-out: the episode was cut, not ended.
        self.rew[t] = rew + self.cfg.gamma * self.val[t] * timeout.float()
        self.done[t] = done
        self.hc = reset_memory(self.hc, done)
        self.t += 1

    def update(self, last_priv):
        cfg = self.cfg
        T, N = cfg.steps, self.N
        with torch.no_grad():
            self.critic.norm.update(self.priv.reshape(T * N, -1))
            last_val = self.critic(last_priv)
            adv = torch.zeros(T, N, device=self.device)
            gae = torch.zeros(N, device=self.device)
            for t in reversed(range(T)):
                nv = last_val if t == T - 1 else self.val[t + 1]
                nonterm = (~self.done[t]).float()
                delta = self.rew[t] + cfg.gamma * nv * nonterm - self.val[t]
                gae = delta + cfg.gamma * cfg.lam * nonterm * gae
                adv[t] = gae
            ret = adv + self.val
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = dict(value_loss=0.0, surrogate=0.0, entropy=0.0, kl=0.0)
        n_up = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(N, device=self.device)
            for mb in perm.chunk(cfg.minibatches):
                hc0 = (self.hc0[0][:, mb], self.hc0[1][:, mb])
                mean = self.actor.sequence(self.obs[:, mb], hc0, self.done[:, mb])
                std = self.std()
                a = self.act[:, mb]
                logp = (-0.5 * ((a - mean) / std) ** 2 - torch.log(std)
                        - 0.5 * math.log(2 * math.pi)).sum(-1)
                entropy = (torch.log(std) + 0.5 * math.log(2 * math.pi * math.e)).sum()
                with torch.no_grad():
                    old_mean = self.mean[:, mb]
                    so = self.old_std
                    kl = (torch.log(std / so) + (so ** 2 + (old_mean - mean) ** 2) / (2 * std ** 2)
                          - 0.5).sum(-1).mean()
                    if cfg.desired_kl and not self.actor_frozen:
                        if kl > 2 * cfg.desired_kl:
                            self.lr = max(cfg.lr_min, self.lr / 1.5)
                        elif kl < cfg.desired_kl / 2 and kl > 0:
                            self.lr = min(cfg.lr_max, self.lr * 1.5)
                        for g in self.opt.param_groups:
                            g["lr"] = self.lr
                ratio = torch.exp(logp - self.logp[:, mb])
                A = adv[:, mb]
                surr = -torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A).mean()
                v = self.critic(self.priv[:, mb])
                v_old = self.val[:, mb]
                v_clip = v_old + (v - v_old).clamp(-cfg.clip, cfg.clip)
                R = ret[:, mb]
                vloss = torch.max((v - R) ** 2, (v_clip - R) ** 2).mean()
                if self.actor_frozen:
                    loss = cfg.value_coef * vloss
                else:
                    loss = surr + cfg.value_coef * vloss - cfg.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()),
                                         cfg.max_grad_norm)
                if self.actor_frozen:
                    for p in self.actor.parameters():
                        p.grad = None
                self.opt.step()
                stats["value_loss"] += vloss.item()
                stats["surrogate"] += surr.item()
                stats["entropy"] += entropy.item()
                stats["kl"] += kl.item()
                n_up += 1
        self.t = 0
        for k in stats:
            stats[k] /= n_up
        stats["lr"] = self.lr
        stats["std"] = self.std().mean().item()
        stats["mean_return_target"] = ret.mean().item()
        return stats

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    opt=self.opt.state_dict(), lr=self.lr)

    def load_state_dict(self, s, optimizer=True):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        if optimizer and "opt" in s:
            self.opt.load_state_dict(s["opt"])
            self.lr = s.get("lr", self.lr)
