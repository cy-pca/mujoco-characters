# Bundled G1 walking policies

`mjchar walk` (and `mjchar.locomotion.Walker`) evaluates these with numpy alone.
Each `.npz` holds only float32 arrays and loads with
`numpy.load(path, allow_pickle=False)`. The first three were converted from
upstream checkpoints by `tools/import_policies.py`, which reads ONNX with a small
protobuf reader and TorchScript with a restricted unpickler, so neither the
conversion nor mjchar needs torch or onnxruntime. The weights are unchanged:
the conversion transposes matrices to (in, out) and adds the LSTM's two bias
vectors together.

| file | upstream | licence |
|---|---|---|
| `g1_rlgym.npz` | [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) @ `276801e4`, `deploy/pre_train/g1/motion.pt` (sha256 `cf668f75…1759d`) | BSD-3-Clause, `LICENSE.unitree_rl_gym` |
| `g1_rllab.npz` | [unitreerobotics/unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) @ `4960b847`, `deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx` (sha256 `610c27e4…1406f`) | Apache-2.0, `LICENSE.unitree_rl_lab` |
| `g1_playground.npz` | [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) @ `07cd7c56`, `rss2025/mujoco_playground/experimental/sim2sim/onnx/g1_policy.onnx` (sha256 `db2eb258…2a5b`), servo and joint parameters from `rss2025/.../locomotion/g1/xmls/g1_mjx_feetonly.xml` | Apache-2.0, `LICENSE.mujoco_playground` |

The others were trained in this repository by `training/` (see
`training/README.md`) and written by `python -m g1train.export`:

| file | run | network |
|---|---|---|
| `g1_rough.npz` | `rough-v1`, iteration 1200 (sha256 `8ad0431e…27491`) | unitree_rl_gym's layout and inputs, trained on rough and sloped ground |
| `g1_arms.npz` | `arms-v1`, iteration 350, from `g1_rough.npz` (sha256 `a0e98b32…de662`) | the same, with 18 inputs and 6 outputs more for the arms |
| `g1_getup.npz` | `getup-v1`, iteration 1700 (sha256 `3f7b2e9b…0a0a7`) | gets up after a fall, from scratch; for libcvc's `g1_getup_policy` (mjchar does not run it) |

The checkpoints they were exported from (the actor with its critic and optimizer state, to train
on from) are the cvcpkg package `mujoco-characters-g1-checkpoints` (`training/README.md`).

Copyright notices: unitree_rl_gym, Copyright (c) 2016-2023 HangZhou YuShu
TECHNOLOGY CO.,LTD. ("Unitree Robotics"); unitree_rl_lab, Unitree Robotics
(its licence file carries the Isaac Lab Project Developers' Apache header);
mujoco_playground, Copyright Google LLC. Modifications: format conversion
only (see above).

## What each policy expects

The five walking ones run at 50 Hz (control period 0.02 s) over 2 ms MuJoCo steps, take
commands `(vx, vy, wz)` in the pelvis heading frame, and output joint position
targets `default + scale * action` for PD servos. Joint orders below are as
`mjchar.locomotion` names them; `G1_JOINTS` is Menagerie's (and the Unitree
SDK's) order: 6 left leg, 6 right leg, waist yaw/roll/pitch, 7 left arm,
7 right arm.

### g1-rlgym (default)

- Network: LSTM(47→64), then Linear(64→32), ELU, Linear(32→12).
  The hidden state carries over between steps and resets with the walker.
- Observation (47): body angular velocity ×0.25, projected gravity,
  command ×(2, 2, 0.25), leg joint positions − default, leg joint
  velocities ×0.05, last action (12), sin and cos of a 0.8 s gait clock.
- Action: 12 leg joints (hip pitch, roll, yaw, knee, ankle pitch, roll, left
  then right), scale 0.25, default (−0.1, 0, 0, 0.3, −0.2, 0) per leg.
- Servos: kp 100/100/100/150/40/40, kd 2/2/2/4/2/2. The policy's model has a
  rigid waist and arms, so mjchar holds them with stiff PD (waist kp 200,
  arms kp 40). Armature 0.01 and no joint friction, as in its Isaac Gym
  training.
- Trained: Isaac Gym, commands ±1 m/s, ±1 m/s, ±1 rad/s (heading mode).
  mjchar limits it to vx −0.8…1.0, vy ±0.5, wz ±1.0, the range it reaches in
  MuJoCo.
- Original model: unitree_rl_gym's own `g1_12dof.xml`; it runs on the
  Menagerie G1.

### g1-rllab

- Network: MLP 480→512→256→128→29, ELU.
- Observation (480): five-frame histories (oldest first, term by term) of body
  angular velocity ×0.2, projected gravity, command, joint positions −
  default (29), joint velocities ×0.05 and last action (29). Isaac Lab joint
  order (`RLLAB_ORDER`).
- Servos: unitree_rl_lab's `deploy.yaml` gains.
- Trained: Isaac Lab, commands vx −0.5…1.0, vy ±0.3 and **wz ±0.2 rad/s**, so
  it barely turns. It tracks and resists pushes best of the three.

### g1-playground

- Network: observation normalisation, MLP 103→512→256→128→58, swish; tanh of
  the head's first 29 outputs.
- Observation (103): pelvis linear velocity at the IMU site (body frame),
  gyro, gravity, command, joint positions − the `knees_bent` pose, joint
  velocities, last action, cos and sin of two 1.5 Hz gait phases.
- Servos: the training model's position actuators (kp 75 legs, 20 ankle
  pitch, 2 ankle roll and wrists), joint damping, armature and friction loss.
- Trained: MJX on Playground's feet-only G1 MJCF (box feet), commands
  ±1 m/s, ±0.5 m/s, ±1 rad/s. It is the weakest here: about 0.5 falls per
  minute of random commands on the Menagerie G1.

### g1-rough

- Network, observation, action and servos: as g1-rlgym's.
- Trained: `training/` here, recurrent PPO in MuJoCo Warp on the Menagerie
  G1 with its battery (35 kg) and Menagerie's force limits, on ground that
  grows rougher as it learns: slopes to 17 degrees, bumps to ±5 cm, waves
  to 12 cm, blocks and steps to 10 cm, foot friction 0.3 to 1.25.
  Commands vx −1.0…1.2, vy ±0.6, wz ±1.2 (a little past the range mjchar
  allows).

### g1-arms

- Network: LSTM(65→64), Linear(64→32), ELU, Linear(32→18).
- Observation (65): g1-rough's 47, then the six arm joints' positions −
  default, velocities ×0.05 and last actions.
- Action: g1-rough's 12 legs, then left and right shoulder pitch, shoulder
  roll and elbow, scale 0.25, arm default (0, ±0.1, 1.15).
- Trained: from g1-rough, with a reward for each shoulder swinging against
  its hip (0.8 × the hip's swing about its mean) and for the arms staying
  near their default otherwise.
