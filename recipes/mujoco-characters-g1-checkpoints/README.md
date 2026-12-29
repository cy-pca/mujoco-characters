# mujoco-characters-g1-checkpoints

The training checkpoints behind the trained Unitree G1 networks of
[mujoco-characters](https://github.com/cy-pca/mujoco-characters): the iteration of each run that
was picked and shipped. `training/` in that repository trained them (its README tells how) and
exported each one's actor as a float32 `.npz` in `src/mjchar/policies/`, which mjchar and libcvc
run. A checkpoint holds more than the actor: the privileged critic and the optimizer's state,
which training on from the picked iteration needs.

| file | run, iteration | exported as | picked by |
|---|---|---|---|
| `rough-v1/ckpt_1200.pt` | rough-v1, 1200 of 1500 | `g1_rough.npz`: walking on rough and sloped ground | crossed 85 of 90 seeded courses (`picks.csv`) |
| `arms-v1/ckpt_350.pt` | arms-v1, 350 of 400, from `g1_rough.npz` | `g1_arms.npz`: the same, with the arms swinging | crossed 86 of the 90, shoulders swinging against their hips |
| `getup-v1/ckpt_1700.pt` | getup-v1, 1700 of 2000 | `g1_getup.npz`: getting up after a fall | got up after 24, 24, 24 and 20 of 24 shoves at friction 1.0, 0.6, 0.3 and 0.1 |

Their sha256s are in `SHA256SUMS`, and `training/g1train/checkpoints.py` pins the three
checkpoints' own. Beside each checkpoint are the repository's copies of its run's settings
(`config.json`, and `config-resume-<ckpt>.json` for each time the run was resumed),
`picks.csv`, and `restarts.jsonl` and `changes.jsonl` where the run was resumed or its rewards
changed. The training curves are in the repository, in `training/runs/<run>/curves.png`.

## Loading one

Each file is `torch.save` of plain tensors and numbers, so it loads without unpickling code:

```python
import torch
s = torch.load("rough-v1/ckpt_1200.pt", map_location="cpu", weights_only=True)
s["iteration"]          # 1199: the last iteration's index (the file is named for the count)
s["ppo"]["actor"]       # the actor's state_dict (g1train.ppo.Actor: LSTM, Linear, ELU, Linear)
s["ppo"]["critic"]      # the critic's, which also sees the privileged observations
s["ppo"]["opt"], s["ppo"]["lr"]   # Adam's state and the learning rate
s["level"]              # walking: each of the 4096 worlds' terrain level
s["assist"]             # getting up: the crane's share of the weight (0 by then)
```

## Training on from one

From `training/` in a mujoco-characters checkout, with the dependencies its README lists, and
`D` the folder this README is in (`<prefix>/share/mujoco-characters-g1-checkpoints`):

```bash
python -m g1train.train --run runs/rough-v1-on --envs 4096 --iters 100 \
    --resume "$D/rough-v1/ckpt_1200.pt"
python -m g1train.train --run runs/arms-v1-on --arms --envs 4096 --iters 100 \
    --resume "$D/arms-v1/ckpt_350.pt"
python -m g1train.train --task getup --run runs/getup-v1-on --envs 1024 --iters 100 \
    --resume "$D/getup-v1/ckpt_1700.pt"
```

`--iters` counts the iterations after the checkpoint's. A walking checkpoint keeps each world's
terrain level, so it resumes with the number of worlds it was trained with (4096). The other
settings are the defaults the runs used; the run's `config*.json` has every one.

## Checking a copy

```bash
python -m g1train.checkpoints verify <prefix>             # needs torch
python -m g1train.checkpoints verify <prefix> --sums-only # or, in this folder: sha256sum -c SHA256SUMS
```

The first also loads each checkpoint and checks that its actor is, array for array, the network
mjchar ships as `g1_<name>.npz`.

## Licence

MIT (`LICENSE`), except that the rough-ground network was trained on from unitree_rl_gym's G1
weights and the arm-swing one from the rough-ground one: those two are also under unitree_rl_gym's
BSD-3-Clause licence (`LICENSE.unitree_rl_gym`), Copyright (c) 2016-2023 HangZhou YuShu
TECHNOLOGY CO.,LTD. ("Unitree Robotics").
