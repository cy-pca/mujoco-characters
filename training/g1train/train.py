"""Train a G1 policy: walking on rough and sloped ground, or getting up after a fall.

  python -m g1train.train --run runs/rough1 --init <mjchar>/policies/g1_rlgym.npz --iters 1500
  python -m g1train.train --task getup --run runs/getup1 --envs 2048 --iters 2000

Writes into the run directory: config.json (every setting), log.jsonl (one line per iteration),
ckpt_<it>.pt (actor, critic and optimizer; not for the repo), and policy_<it>.npz (the actor in
libcvc's layout, which tools/walk_policies in libcvc turns into C++).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import torch

from . import model as M
from .env import EnvCfg, G1Env, Rewards
from .getup import GetUpCfg, GetUpEnv
from .ppo import PPO, PPOCfg
from .terrain import TerrainSpec


def to_jsonable(x):
    if dataclasses.is_dataclass(x):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", choices=("walk", "getup"), default="walk")
    ap.add_argument("--units", type=int, default=None, help="the actor's LSTM (64; getup 128)")
    ap.add_argument("--hidden", type=int, default=None, help="its ELU layer (32; getup 64)")
    ap.add_argument("--assist", type=float, default=0.5, help="getup: the crane's first share")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--init", help="actor weights to start from (.npz, libcvc's layout)")
    ap.add_argument("--resume", help="checkpoint (.pt) to resume from")
    ap.add_argument("--critic-warmup", type=int, default=30,
                    help="iterations training only the critic, the actor held")
    ap.add_argument("--flat", action="store_true", help="flat ground, no curriculum")
    ap.add_argument("--arms", action="store_true", help="walk: swing the arms too (18 actions)")
    ap.add_argument("--init-level", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init-std", type=float, default=0.5)
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--menagerie", default=None)
    args = ap.parse_args(argv)

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0"
    torch.manual_seed(args.seed)
    getup = args.task == "getup"
    if getup:
        ecfg = GetUpCfg(num_envs=args.envs, seed=args.seed, assist=args.assist)
    else:
        ecfg = EnvCfg(num_envs=args.envs, seed=args.seed, init_level_max=args.init_level,
                      terrain=None if args.flat else TerrainSpec(seed=args.seed),
                      curriculum=not args.flat, arms=args.arms)
    pcfg = PPOCfg(lr=args.lr, init_std=args.init_std, entropy_coef=args.entropy,
                  units=args.units or (128 if getup else 64),
                  hidden=args.hidden or (64 if getup else 32))
    menagerie = M.find_menagerie(args.menagerie)
    # A resumed run keeps its first config.json and records its own beside it.
    cfg_path = run / "config.json"
    if args.resume and cfg_path.exists():
        cfg_path = run / f"config-resume-{Path(args.resume).stem}.json"
    cfg_path.write_text(json.dumps(dict(
        args=vars(args), env=to_jsonable(ecfg), ppo=to_jsonable(pcfg),
        model=dict(menagerie=str(menagerie), timestep=M.TIMESTEP, decimation=M.DECIMATION,
                   battery_mass=M.BATTERY_MASS, kp=M.KP.tolist(), kd=M.KD.tolist(),
                   pose=M.POSE.tolist(), armature=M.ARMATURE, frictionloss=M.FRICTIONLOSS),
        versions=dict(torch=torch.__version__, mujoco=__import__("mujoco").__version__,
                      mujoco_warp=getattr(__import__("mujoco_warp"), "__version__", "?"),
                      warp=__import__("warp").__version__),
    ), indent=2))

    t0 = time.time()
    env = GetUpEnv(ecfg, menagerie, dev) if getup else G1Env(ecfg, menagerie, dev)
    print(f"env ready: {args.envs} worlds in {time.time() - t0:.1f} s", flush=True)
    ppo = PPO(env.num_obs, env.num_priv, env.num_actions, args.envs, pcfg, dev)
    start = 0
    if args.init:
        ppo.actor.load_npz(args.init)
        with torch.no_grad():
            ppo.actor.log_std.fill_(torch.log(torch.tensor(args.init_std)))
    if args.resume:
        s = torch.load(args.resume, map_location=dev)
        ppo.load_state_dict(s["ppo"])
        start = s["iteration"] + 1
        if getup:
            env.assist = s.get("assist", env.assist)
        else:
            env.level.copy_(s.get("level", env.level))

    t_before = 0.0  # wall time of the iterations before a resume, so the log's time runs on
    if args.resume and (run / "log.jsonl").exists():
        # Iterations logged after the checkpoint were lost with the run that logged them: drop
        # them (kept aside) and note the restart.
        rows = [r for r in (run / "log.jsonl").read_text().splitlines() if r]
        keep = [r for r in rows if json.loads(r)["it"] < start]
        lost = [r for r in rows if json.loads(r)["it"] >= start]
        if lost:
            with open(run / f"log-lost-{start}.jsonl", "a") as f:
                f.write("\n".join(lost) + "\n")
        (run / "log.jsonl").write_text("".join(r + "\n" for r in keep))
        if keep:
            t_before = json.loads(keep[-1])["time"]
        with open(run / "restarts.jsonl", "a") as f:
            f.write(json.dumps(dict(iteration=start, checkpoint=str(args.resume), lost=len(lost),
                                    when=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
                    + "\n")
    log = open(run / "log.jsonl", "a")
    obs, priv = env.observe()
    for it in range(start, start + args.iters):
        ppo.actor_frozen = it < start + args.critic_warmup and bool(args.init) and not args.resume
        t_it = time.time()
        sums = {}
        keys = (("ep_return", "success", "stood", "t_stand", "stay", "bad") if getup else
                ("ep_len", "ep_return", "fell", "track_err", "why_contact", "why_tilt", "why_low",
                 "why_bad"))
        eps = dict(n=0, **{k: 0.0 for k in keys})
        level = 0.0
        efc_max = 0
        for _ in range(pcfg.steps):
            a = ppo.act_step(obs, priv)
            obs, priv, rew, done, timeout, info, terms = env.step(a)
            ppo.record(rew, done, timeout)
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.mean()
            if "n_done" in info:
                n = info["n_done"]
                eps["n"] += n
                for k in keys:
                    eps[k] += info[k] * n
                if "efc_max" in info:  # the most constraint rows any world used, against njmax
                    efc_max = max(efc_max, info["efc_max"])
            level = info.get("assist" if getup else "level", 0.0)
        t_sim = time.time() - t_it
        stats = ppo.update(priv)
        t_all = time.time() - t_it
        rec = dict(it=it, time=t_before + time.time() - t0, fps=args.envs * pcfg.steps / t_all,
                   t_sim=t_sim, t_learn=t_all - t_sim, frozen=ppo.actor_frozen,
                   **{"assist" if getup else "level": level},
                   **stats, **{f"r_{k}": v.item() / pcfg.steps for k, v in sums.items()})
        if eps["n"]:
            for k in keys:
                rec[k] = eps[k] / eps["n"]
            rec["episodes"] = eps["n"]
        if getup:
            rec["efc_max"] = efc_max
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if it % 5 == 0 and getup:
            print(f"it {it} fps {rec['fps']:.0f} sim {t_sim:.2f}s learn {t_all - t_sim:.2f}s "
                  f"assist {level:.2f} success {rec.get('success', 0):.2f} "
                  f"stood {rec.get('stood', 0):.2f} t_stand {rec.get('t_stand', 0):.1f} "
                  f"stay {rec.get('stay', 0):.2f} ret {rec.get('ep_return', 0):.2f} "
                  f"efc {rec.get('efc_max', 0):.0f} "
                  f"std {stats['std']:.3f} lr {stats['lr']:.1e} kl {stats['kl']:.4f} "
                  f"vloss {stats['value_loss']:.4f}", flush=True)
        elif it % 5 == 0:
            print(f"it {it} fps {rec['fps']:.0f} sim {t_sim:.2f}s learn {t_all - t_sim:.2f}s "
                  f"level {level:.2f} ep_len {rec.get('ep_len', 0):.1f} fell {rec.get('fell', 0):.2f} "
                  f"track {rec.get('track_err', 0):.3f} trk {rec.get('r_tracking_lin_vel', 0):.3f} "
                  f"std {stats['std']:.3f} lr {stats['lr']:.1e} kl {stats['kl']:.4f} "
                  f"vloss {stats['value_loss']:.4f}", flush=True)
        if (it + 1) % args.save_every == 0 or it == start + args.iters - 1:
            torch.save(dict(ppo=ppo.state_dict(), iteration=it,
                            **(dict(assist=env.assist) if getup else dict(level=env.level.clone()))),
                       run / f"ckpt_{it + 1}.pt")
            ppo.actor.export_npz(run / f"policy_{it + 1}.npz", iteration=it + 1,
                                 run=str(run.name))
    log.close()


if __name__ == "__main__":
    main()
