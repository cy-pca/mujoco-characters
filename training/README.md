# Training G1 policies (`g1train`)

Trains the Unitree G1's walking, arm-swing and get-up networks on MuJoCo Warp, on one GPU, and
exports them in the layout mjchar (`src/mjchar/policies/`) and libcvc
(`tools/walk_policies/gen_g1_trained_weights.py`) evaluate. The robot is libcvc's G1
(transfix/libcvc#2126): the Menagerie's `unitree_g1` with a 1.658858 kg battery welded in the
torso (35 kg in all), position servos with unitree_rl_gym's gains, each motor's torque limited
to the Menagerie's force range, a 2 ms step and the policy at 50 Hz.

| Task | Network | What it learns |
|---|---|---|
| `--task walk` | unitree_rl_gym's: LSTM 64 over 47 inputs, ELU 32, 12 leg outputs | velocity commands over rough and sloped ground, from unitree_rl_gym's weights |
| `--task walk --arms` | the same with 18 more inputs and 6 arm outputs | the same, each arm swinging against its own leg |
| `--task getup` | LSTM 128 over 75 inputs, ELU 64, 23 outputs (legs, waist, shoulders, elbows) | standing up from a fall on floors from ice to rubber |

## Setup

Python 3.11 or newer with torch (CUDA), numpy, `mujoco` and `mujoco-warp` 4.0.0, and the
Menagerie. On Windows with an NVIDIA GPU, everything but MuJoCo Warp comes from cvcpkg (torch
2.8.0 for CUDA 12.8):

```bash
cvcpkg install python311 torch-cp311-cuda numpy-cp311 mujoco mujoco-menagerie --prefix ./g1train-deps
g1train-deps/python.exe -m pip install mujoco-warp==4.0.0   # brings warp-lang
```

Run everything from this folder (`training/`), with `--menagerie` the prefix that holds
`share/mujoco-menagerie` (or set `MUJOCO_MENAGERIE`).

## Training

```bash
# Rough ground, from unitree_rl_gym's weights (as rough-v1 was run):
python -m g1train.train --run runs/rough-v1 --envs 4096 --iters 1500 \
    --init ../src/mjchar/policies/g1_rlgym.npz --critic-warmup 20 --init-std 0.2 \
    --menagerie ./g1train-deps
# Arm swing, from the rough-ground network (as arms-v1 was run):
python -m g1train.train --run runs/arms-v1 --arms --envs 4096 --iters 400 \
    --init ../src/mjchar/policies/g1_rough.npz --critic-warmup 20 --init-std 0.2 --init-level 5 \
    --menagerie ./g1train-deps
# Getting up, from scratch (getup-v1 got there in stages: see below):
python -m g1train.train --task getup --run runs/getup-v1 --envs 1024 --iters 2000 \
    --menagerie ./g1train-deps
```

A run folder gets `config.json` (every setting), `log.jsonl` (one line per iteration), the
actor as `policy_<it>.npz` and a full checkpoint `ckpt_<it>.pt` (actor, critic, optimizer;
`--resume` takes one) every `--save-every` iterations. 4096 walking worlds take about 5 GB of
GPU memory and run at 8000 to 10000 control steps a second on an RTX 4070 Laptop.

- **Walking** (`env.py`): recurrent PPO with a critic that sees more than the actor (the true
  velocity, the ground's heights around the robot, contact forces, the randomized friction,
  mass and gains). Rewards are unitree_rl_gym's G1's plus the motors' squared torque and
  positive power and stumbling. 20 s episodes; commands vx −1 to 1.2 m/s, vy ±0.6 m/s, wz
  ±1.2 rad/s, redrawn every 10 s; shoves to 1 m/s every 4 to 8 s; the feet's friction 0.3 to
  1.25, −1 to 2 kg on the torso, servo gains ±10 %.
- **Ground** (`terrain.py`): 8 m tiles in ten levels of twelve kinds (flat, slopes to 17 degrees,
  rough slopes, bumps to 5 cm, waves to 12 cm, blocks to 10 cm, stairs to 10 cm) as one height
  field of 0.25 m cells. Finer cells snag the feet on MuJoCo's cell prisms. A world that walks
  out its episode tracking within 0.25 m/s goes up a level; one that falls or tracks worse than
  0.5 m/s goes down.
- **Arms** (`--arms`): the actor's new weights start at zero, so it starts as the network it
  comes from with its arms held at their walking pose (hanging, elbows 25 degrees from
  straight). Rewarded for each shoulder's pitch following 0.8 times its own hip's pitch,
  reversed, about the hip's running mean, and for the elbows and shoulder roll staying near
  their pose.
- **Getting up** (`getup.py`): each episode starts from a bank of falls made in simulation
  (dropped in random poses from 1.1 m, or knocked over standing, set moving at 1.5 to
  3.5 m/s), on a plane whose friction with the robot is drawn from 0.1 to 1.25. A crane lifts
  at the torso while it learns: a share of its weight (`--assist`, the first share) while the
  pelvis is under 0.45 m, fading to nothing at the standing height; the share falls as more
  robots get up. (A crane that let go at a fixed height taught the robot to bounce on it.)
  Rewarded for height and uprightness; with the torso upright, for the legs nearing their stand
  pose (a broad kernel: without it, it squats and shuffles about and never straightens); and,
  standing, for the stand pose, standing still and its feet down. Charged for each of the
  pelvis, torso, knees and hips on the ground (without it, it learns to kneel upright and stays
  there) and for the pelvis's speed, among the usual costs.

## Evaluating, plotting and exporting

```bash
# Cross seeded courses (3 m run-up, 10 m of the feature, 0.25 m cells) on CPU MuJoCo; the 90
# tries of picks.csv (an 18-output network also reports its arms' swing):
python -m g1train.evaluate --policy runs/rough-v1/policy_1200.npz --seeds 4 --speed 0.6 0.8 1.0
# Shove a standing robot over and let a get-up network stand it up, over friction:
python -m g1train.getup_eval --policy runs/getup-v1/policy_1700.npz --directions 24 \
    --friction 1.0 0.6 0.3 0.1
# Curves (needs matplotlib) and a small CSV of them; dashed lines at restarts and changes:
python -m g1train.plot runs/rough-v1 --csv runs/rough-v1/log.csv --mark 1200:shipped
# The actor as a float32-only .npz for mjchar and libcvc, with its sha256:
python -m g1train.export runs/rough-v1/policy_1200.npz --name rough
```

The courses come from a seed by SplitMix64, and libcvc's `physics_g1_walk_test` draws the same
ones, so the two report on the same ground.

## The runs

`runs/<name>/` keeps each shipped run's settings (`config.json`, and `config-resume-<ckpt>.json`
for each resume), `log.csv` (the plotted columns of each iteration), `curves.png`, and
`restarts.jsonl` / `changes.jsonl` where it was resumed or its rewards changed (dashed lines on
the curves). The checkpoints are not in the repository: the picked ones are a cvcpkg package
(see [The checkpoints](#the-checkpoints)). All three ran on one RTX 4070 Laptop
(8 GB) under Windows 11, on MuJoCo Warp 4.0.0 and torch 2.8.0 (CUDA 12.8).

- **rough-v1** (`g1_rough.npz`): 4096 worlds, 1500 iterations in 6.0 h, from unitree_rl_gym's
  weights. The machine rebooted at iteration 623; the run resumed from its iteration-600
  checkpoint (`restarts.jsonl`; the dip after 600 on the curves is every world restarting at
  once, so for some 40 iterations only falls could end an episode). Every 50th checkpoint from
  600 on was evaluated on 90 tries (`picks.csv`: the eleven courses of `g1train.evaluate`, bumps
  and blocks from 4 seeds and the rest from 2 offsets, at 0.6, 0.8 and 1.0 m/s); iteration 1200
  crossed 85 and is shipped. unitree_rl_gym's own network crosses 42 of the same 90.
- **arms-v1** (`g1_arms.npz`): 4096 worlds, 400 iterations in 1.8 h, from `g1_rough.npz`
  (rough-v1's iteration 1200). Checkpoints 300, 350 and 400 were evaluated on the same 90 tries
  (`picks.csv`, with each arm's swing); iteration 350 crossed 86, its shoulders swinging 0.125 rad
  (standard deviation) against their hips (correlation −0.94), and is shipped.
- **getup-v1** (`g1_getup.npz`, for libcvc): 2000 iterations in 4.3 h, in stages, each resumed
  from the last one's checkpoint (`restarts.jsonl`; each stage's settings in
  `config-resume-<ckpt>.json`, the reasons in `changes.jsonl`):
  - 0 to 249, 512 worlds: a pilot with the fading crane and the cost on vertical speed. A first
    pilot, with a crane that let go at 0.70 m, had taught the robot to bounce on it;
  - 250 to 349, 1024 worlds: it learned to sit up and kneel upright, and stayed kneeling;
  - 350 to 699: the cost for the pelvis, torso, knees and hips on the ground; it left the kneel
    for a squat and shuffled about in it;
  - 700 to 1999: the legs' reward and the cost on horizontal speed; it stood within 100
    iterations, and the crane's share fell from its 60 % cap to none by iteration 1300.

  Every 50th checkpoint from 1700 on was shoved over from 24 directions at friction 1.0, 0.6,
  0.3 and 0.1 (`g1train.getup_eval`, `picks.csv`); iteration 1700 got up after 24, 24, 24 and 20
  of them, in 4.3, 3.8, 5.0 and 6.9 s on average, and is shipped. In libcvc it gets up after
  each of `GetsUpAfterAFall`'s 8 shoves.

## The checkpoints

The three shipped iterations' checkpoints (`ckpt_<it>.pt`: the actor, the critic and the
optimizer's state, which `--resume` takes) are the cvcpkg data package
`mujoco-characters-g1-checkpoints` (`../recipes/mujoco-characters-g1-checkpoints/`), 9.5 MB:
rough-v1's 1200, arms-v1's 350 and getup-v1's 1700, each with its run's files from
`runs/<run>/` except the curves and `log.csv`, and a SHA256SUMS. `g1train/checkpoints.py` pins
their sha256s, stages them from the run folders and checks a copy:

```bash
cvcpkg install mujoco-characters-g1-checkpoints --prefix ckpts
# Every sha256, and each checkpoint's actor against src/mjchar/policies/g1_<name>.npz (torch):
python -m g1train.checkpoints verify ckpts
# Train on from one (--iters is how many more iterations to run):
python -m g1train.train --run runs/rough-v1-on --envs 4096 --iters 100 \
    --resume ckpts/share/mujoco-characters-g1-checkpoints/rough-v1/ckpt_1200.pt

# Making the package, from the run folders (a checkpoint that is not the pinned one is refused):
python -m g1train.checkpoints stage --runs runs --prefix stage
cvcpkg pack ../recipes/mujoco-characters-g1-checkpoints --from-prefix stage --platform any \
    --local --output-dir dist
```

The recipe builds nothing (`source: type: none`): `pack --from-prefix` packs the staged tree as
it is. The package's own README, `share/mujoco-characters-g1-checkpoints/README.md`, tells what
each file holds and how to train on from each checkpoint. `tests/test_training.py` checks an
installed copy too when `MJCHAR_G1_CHECKPOINTS` names its prefix and torch is installed.
