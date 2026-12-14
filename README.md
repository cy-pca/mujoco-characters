# mujoco-characters (`mjchar`)

Rigged humanoid characters (Meshy.ai exports, or any skinned humanoid GLB) in MuJoCo.

This is **level 1** of the Meshy → MuJoCo plan: the character is a visual
`<skin>` on a Menagerie robot (Unitree G1). The robot keeps its validated
physics, actuators and any policy trained for it, and the character's mesh
deforms with the robot's bodies. The same GLB reader and bone mapping are the
start of level 2 (build an MJCF body from the rig and drive it with Meshy
animation clips) and level 3 (motion-imitation policies per character).

![G1 with a character skin: robot on the left, skin on the right](docs/evidence/g1_skin_demo.gif)

The character above is the **synthetic test rig** in `src/mjchar/testrig.py`,
not a Meshy export. No real Meshy file was available when this was written. See
[Using a real Meshy export](#using-a-real-meshy-export).

More evidence in `docs/evidence/`: an MP4 of the full 21 s routine, a contact
sheet (robot | robot + skin | skin only at eight moments) and a close-up still.

## Install from cvcpkg

The tool is the `mujoco-characters` package in the `cy-pca` organisation on
[cvcpkg.org](https://cvcpkg.org). Installing it brings everything it needs from
cvcpkg: Python 3.12, numpy, MuJoCo, the Menagerie robot models, Pillow, and the
viewer's GLFW and OpenGL bindings. Add `ffmpeg-cli` if you want
`mjchar demo --render` to write an MP4 as well as the GIF.

```bash
cvcpkg install mujoco-characters ffmpeg-cli --prefix ./deps
```

Then (Linux and macOS shown; on Windows run `deps\bin\mjchar.cmd`):

```bash
deps/bin/mjchar testrig out/testrig.glb                  # or use your Meshy GLB
deps/bin/mjchar inspect out/testrig.glb                  # skeleton and bone mapping
deps/bin/mjchar skin out/testrig.glb -o out/g1_testrig   # writes out/g1_testrig/unitree_g1_testrig.xml
deps/bin/mjchar demo out/g1_testrig/unitree_g1_testrig.xml --viewer
deps/bin/mjchar demo out/g1_testrig/unitree_g1_testrig.xml --render out/evidence
```

`mjchar demo` without `--viewer` or `--render` runs the routine headless and
prints whether the robot stayed up.

`mjchar skin` finds Menagerie in the running interpreter's prefix
(`share/mujoco-menagerie`), in `$CVCPKG_PREFIX`, or at `--menagerie` /
`$MUJOCO_MENAGERIE`. The output folder is self-contained: the XML (the full G1
scene with the skin added through `mujoco.MjSpec`), the G1 meshes copied from
Menagerie with its BSD-3 licence, the character texture as PNG, and a `.json`
sidecar with the conversion report and the reference pose. It also writes the
skin as MuJoCo's SKN file (`<robot>_<name>.skn`), which a program without
MuJoCo can read and pose on the robot's bodies.

The package ships one ready-made skin in `share/mujoco-characters/skins/`:
`g1_mannequin.skn` and its texture `g1_mannequin.png`, the test rig bound to
the G1 (`skins/README.md`). libcvc draws an Ariadne `humanoid@1` avatar with it
when its archetype names it.

In the viewer the robot's visual geoms (group 2) start hidden. Press `2` to
show the robot under the skin. `--show-robot` starts with it visible.

## Walking on velocity commands

`mjchar walk` makes the G1, or a character skinned onto it, walk on velocity
commands `(vx, vy, wz)`: forward and leftward speed in m/s and yaw rate in
rad/s, in the robot's heading frame. The commands can come from a user (an
avatar) or a program (an agent):

```bash
deps/bin/mjchar walk                                   # Menagerie G1 in the viewer, keyboard
deps/bin/mjchar walk out/g1_testrig/unitree_g1_testrig.xml   # the character walks
deps/bin/mjchar walk --script tour                     # built-in 48 s tour; or your JSON script
deps/bin/mjchar walk --goto "2,0 2,2 0,2 0,0"          # waypoints (world metres)
deps/bin/mjchar walk --gamepad                         # first GLFW gamepad (untested)
deps/bin/mjchar walk --random 7 --seconds 300 --headless   # soak test, prints JSON stats
deps/bin/mjchar walk --script tour --render out/       # MP4 (ffmpeg-cli), GIF, contact sheet
deps/bin/mjchar walk --bench out/bench.json            # the measurements below
```

**Keyboard** (viewer): Up/Down or numpad 8/2 faster/slower, Left/Right or
numpad 4/6 turn, Insert/Delete or numpad 7/9 step sideways, Home or numpad 5/0
stop. Each press changes the command by 0.1 m/s or 0.2 rad/s.
`mujoco.viewer` reports presses but not releases, so the keys work like a
throttle, and letters are left to the viewer's own shortcuts. If the robot
falls, it is stood up again where it fell after a second.

**Scripts** are JSON: `{"loop": false, "segments": [{"seconds": 3, "vx": 0.5},
{"seconds": 2, "wz": 0.8, "label": "turn"}]}`.

**From code:**

```python
import mujoco
from mjchar.locomotion import Walker

model = mujoco.MjModel.from_xml_path("out/g1_testrig/unitree_g1_testrig.xml")
data = mujoco.MjData(model)
walker = Walker(model)              # retunes the G1's servos for the policy
walker.reset(data)                  # stand at the origin
walker.set_command(0.6, 0.0, 0.3)   # clipped to the policy's range, then ramped
for _ in range(500):                # 10 s
    walker.step(data)               # 20 ms: the policy, then 10 physics steps
print(walker.measured(data), walker.fallen(data))
```

`mjchar.commands` has the sources the CLI uses (`Keyboard`, `Gamepad`,
`Script`, `Random`, `Waypoints`) and `from_intent`/`Intent`. Those map an
Ariadne One World avatar intent (a world-frame move and an absolute facing yaw)
to walker commands.

### The policies

Three pretrained policies are bundled. They run in numpy, with no torch or
onnxruntime. Sources, licences, observation layouts and gains are in
[`src/mjchar/policies/README.md`](src/mjchar/policies/README.md).
`tools/import_policies.py` converts the upstream files.

- **`g1-rlgym`** (default): Unitree's unitree_rl_gym G1, an LSTM driving the
  12 leg joints. The waist and arms are held.
- **`g1-rllab`**: Unitree's unitree_rl_lab G1-29dof velocity policy, all
  29 joints. It is the steadiest of the three but was trained to turn at only
  0.2 rad/s.
- **`g1-playground`**: Google DeepMind's MuJoCo Playground G1 joystick policy.

The walker gives the G1 the servo gains each policy was trained with, so any
scene containing the Menagerie G1 works, including those from `mjchar skin`. By
default it also adds an integral term on the measured velocity error to the
command (`--no-correct` turns it off). Without that term, g1-rlgym drifts
forward at about 0.12 m/s when told to stand and turns 10–30 % slower than
commanded. With it, g1-rlgym tracks to within a few cm/s.

### Measured

These are `mjchar walk --bench` on the Menagerie G1, flat ground, MuJoCo 4.0.0
(`docs/evidence/walk/bench_*.json`):

| | g1-rlgym (default) | g1-rllab | g1-playground |
|---|---|---|---|
| command range vx / vy / wz | −0.8…1.0 / ±0.5 / ±1.0 | −0.5…1.0 / ±0.3 / ±0.2 | ±1.0 / ±0.5 / ±1.0 |
| tracking, 11 steady commands, worst error | 0.023 m/s, 0.014 rad/s | 0.050 m/s; turns in place at about 0.02 of 0.2 rad/s | 0.18 m/s, 0.18 rad/s |
| 10 min of random commands (200 commands held 1–5 s): falls | **0** | 0 | 6 (0.6/min) |
| same, RMS error per command vx / vy / wz | 0.18 / 0.09 m/s / 0.07 rad/s | 0.07 / 0.07 / 0.05 | 0.27 / 0.16 / 0.22 |
| kick to the pelvis survived from all 8 directions (standing; walking 0.5 m/s) | 1.0 m/s; 1.0 m/s | 1.25; 1.25 | 0.5; 1.0 |
| 0.1 s push on the torso survived from all 8 directions | 10 N s (20 N s from 7 of 8) | 30 N s; 20 N s | none standing; 10 N s walking |

- The random-command error is the mean velocity over the second half of each
  hold, minus the command. Short holds still include some of the ramp, so it
  is larger than the steady-state error in the row above.
- The pelvis sways and twists with every step: the instantaneous yaw rate
  swings by about ±1.5 rad/s around its mean. The viewer and renders show 1 s
  means.
- The robot weighs 33.3 kg, so 10 N s is about 0.3 m/s for the whole body,
  applied high up.

The test character walking the tour (48 s, no falls; MP4 in
`docs/evidence/walk/`):

![Test character walking the tour: eight moments](docs/evidence/walk/unitree_g1_t_walk_contact_sheet.png)

## Develop and package

To work on the code, install the dependencies instead of the package and run
from the checkout:

```bash
cvcpkg install python312 numpy-cp312 mujoco-core-cp312 mujoco-menagerie pillow-cp312 glfw-cp312 pyopengl-cp312 ffmpeg-cli --prefix ./deps
export PYTHONPATH=src
deps/bin/python3.12 -m mjchar --help          # Windows: deps\python.exe -m mjchar --help
deps/bin/python3.12 -m unittest discover -s tests
```

The tests take about half a minute. They check the bone aliases, that the
centimetre and metre rigs load the same, and that MuJoCo's own skinning
(`MjvScene.skinvert`) reproduces the bind mesh at the reference pose and matches
the reference implementation at the stand pose. The walking tests (`tests/test_walk.py`) check
that the bundled policies load, that the G1 stands still and tracks a walking
turn, that every policy walks, that a skinned character walks, the waypoint
source, the keyboard and the One World intent mapping.

The cvcpkg recipe is `recipes/mujoco-characters/`. It builds the wheel with the
prefix's Python and installs it with a relocatable `bin/mjchar` launcher. There
are two bundles: a noarch one for Linux, macOS and the BSDs, and one for
Windows, whose Python keeps packages under `Lib\site-packages`. To build one
locally:

```bash
cvcpkg install python312 setuptools-cp312 --prefix ./build-deps     # add powershell on Windows
cvcpkg pack mujoco-characters --local --recipes-dir recipes --platform any --prefix ./build-deps --output-dir dist
```

The `package` workflow runs the tests, packs both bundles and installs each one
into a fresh prefix on every pull request. Running it by hand on `main` with
`publish` set publishes both bundles to the `cy-pca` organisation. Bump
`cvc_revision` in the recipe (or `version` in `pyproject.toml`,
`src/mjchar/__init__.py` and the recipe) before publishing again.

## How it works

1. **Read the GLB** (`gltf.py`, pure numpy). Rebuild the mesh in its bind pose
   in world space from the skin's joint transforms and inverse bind matrices.
   Units come out in metres whatever the file uses (Meshy's default rig is in
   centimetres under a 0.01-scaled node). Convert glTF axes (Y up, facing +Z) to
   MuJoCo's (Z up, facing +X), and turn the character to face +X using its
   left/right bones.
2. **Map bone names** (`bones.py`) to canonical Mixamo names. Bones that don't
   map (fingers, twist and end bones) are bound through their nearest mapped
   ancestor.
3. **Pose the robot like the character** (`retarget.solve_reference_pose`).
   A small least-squares IK per limb makes the G1's upper arm, forearm, thigh
   and shin parallel to the character's (T- or A-pose), keeping the feet flat.
4. **Re-proportion the character** (`retarget.fit_character`). Scale it
   uniformly to the G1's leg length, then apply per-bone affine maps blended by
   the skin weights. Each limb segment is stretched along its axis so the
   character's shoulder, elbow, wrist, hip, knee and ankle land on the G1's.
   The trunk is mapped from hip centre to shoulder centre, with the width
   scaled to the robot's hips at the bottom and shoulders at the top. Head,
   hands and feet stay rigid (feet squashed so the sole meets the G1's sole).
   `--no-fit` skips this step (uniform scale only).
5. **Bind** (`retarget.bind_skin`). Merge the character's bone weights onto G1
   bodies. Each body's world pose in the reference configuration becomes its
   `bindpos`/`bindquat`. MuJoCo then skins every frame with
   `v = X_body(t) · X_body(bind)⁻¹ · v_bind`.

## Bone map (G1)

| Canonical (Mixamo) | Meshy `meshyrig` | G1 body driving it | G1 joint the bone's head lands on |
|---|---|---|---|
| Hips | Hips | `pelvis` | hip centre (trunk map) |
| Spine, Spine1, Spine2 | Spine, Spine01, Spine02 | `torso_link` | trunk map |
| Neck, Head | neck, Head | `torso_link` (G1 has no neck joint) | rigid on the trunk |
| L/R Shoulder (clavicle) | LeftShoulder | `torso_link` | trunk map |
| L/R Arm | LeftArm | `left_shoulder_yaw_link` | `left_shoulder_roll_link` origin |
| L/R ForeArm | LeftForeArm | `left_elbow_link` → `left_wrist_roll_link` (weight split along the forearm for twist) | `left_elbow_link` origin |
| L/R Hand (+ fingers) | LeftHand | `left_wrist_yaw_link` | `left_wrist_pitch_link` origin |
| L/R UpLeg | LeftUpLeg | `left_hip_yaw_link` | `left_hip_pitch_link` origin |
| L/R Leg | LeftLeg | `left_knee_link` | `left_knee_link` origin |
| L/R Foot, ToeBase | LeftFoot, LeftToeBase | `left_ankle_roll_link` | `left_ankle_pitch_link` origin |

Right side mirrors left. The table lives in `src/mjchar/robots.py`; a new
robot is a new `RobotProfile` there.

Name conventions recognised (`bones.canonical_name`):

- Mixamo (`mixamorig:Hips`, also `mixamorig1:` / `mixamorig_` and `Armature|` prefixes).
- Meshy's default `meshyrig` (`Spine01`, `Spine02`, `neck`, `head_end`, `headfront`).
- UE5 Mannequin (`pelvis`, `spine_01..05`, `thigh_l`, `calf_l`, `ball_l`,
  `clavicle_l`, `upperarm_l`, `lowerarm_l`; twist bones ignored).
- Unity Humanoid (`LeftUpperLeg`, `LeftLowerArm`, `Chest`, `UpperChest`, `LeftToes`).

Anything else: `--bone-map map.json` with `{"source bone": "CanonicalName"}`.

## Limits

- **G1 only so far.** Booster T1 (Apache-2.0 in Menagerie) needs its own
  profile in `robots.py`: body names, landmarks, IK joints.
- **Proportions follow the robot.** The G1's arms are short for a human of
  its height. The test rig's upper arm shrinks to 0.85× and its forearm to
  0.71×, legs change by less than 6%. A character much bulkier than the G1 will
  have the robot poke through if both are drawn. Use skin-only view.
- **No fingers, toes, neck, face or jaw motion.** The G1 (29-DoF Menagerie
  model) has rubber hands, rigid feet and a head fixed to the torso, so those
  bones ride on the wrist, ankle and torso.
- **Linear blend skinning.** MuJoCo skins are LBS. Large twists pinch (the
  forearm weight split spreads wrist roll along the forearm) and deep bends
  lose volume. Meshy's auto-weights are untested here.
- **One texture.** The base-colour texture of the first material is used
  (JPEG/WebP converted to PNG with Pillow). Normal, metallic and roughness
  maps and vertex colours are dropped. Extra materials share the first texture.
- **GLB features not supported:** Draco and meshopt compression, sparse
  accessors, morph targets. Animation clips are parsed (`gltf.Animation`) but
  not used until level 2.
- **`mjchar demo` has no learned policy.** It uses the G1's own position servos on
  a scripted routine (squat, wave, waist twist, march in place) plus an
  ankle-strategy balance term that keeps the centre of mass over the feet.
  The squat, wave and twist are steady. The march is quasi-static: the feet
  lift only 2-3 cm and the feet drift up to 7 cm over the eight steps.
  For walking, use `mjchar walk`, which runs a trained policy (see
  [Walking](#walking-on-velocity-commands)).
- **Walking is on flat ground only, with the arms held.** The default policy
  drives the legs; the waist and arms are held still (it was trained with a
  rigid upper body), so the character does not swing its arms. Rough terrain,
  stairs and getting up after a fall are not covered: after a fall `mjchar walk`
  stands the robot up again where it fell.

## Using a real Meshy export

Development so far used only the synthetic rig. To check the tool on a real
character:

1. In Meshy, rig a humanoid (T- or A-pose, textured, facing +Z) and download
   the **rigged GLB**. Either the default skeleton or the Mixamo template
   works. The API equivalent is `POST /openapi/v1/rigging`, then
   `rigged_character_glb_url`.
2. Run `python -m mjchar inspect character.glb`. Check that every core bone
   maps (missing ones are listed) and note the names. Meshy's docs say the
   default `meshyrig` skeleton has 24 bones with Mixamo-like names. The 24
   names assumed here are inferred from those docs and need confirming
   against a real file. A third-party test reported non-standard spine and
   clavicle names, so expect to add aliases or a `--bone-map`.
3. Run `python -m mjchar skin character.glb -o out/meshy`, then the demo.

**Licensing of Meshy assets: check which Meshy plan a character was generated
under before using it commercially.** As of 2026-11, Meshy's pricing docs say free-plan outputs are
CC BY 4.0: commercial use is allowed with attribution, and Meshy suggests a
credit line in the readme or product page. Pro and higher plans give a private
licence with full commercial use. Models generated while on a paid plan keep
those rights after a downgrade. Nothing here assumes which plan applies.

## Next (level 2)

`mjchar.gltf` already reads the skeleton, weights, inverse bind matrices and
animation clips. Level 2 turns the rig into an MJCF body:

- a capsule per bone fitted to the vertices it dominates;
- hinge or ball joints from the bone frames, with limits from the clips' range of motion;
- position actuators;
- the skin bound with the same `bind_skin`;
- Meshy's walk/run clips replayed as kinematic targets or reference motion.

Level 3 trains tracking policies per character on those clips (mjlab).

## Layout

```
src/mjchar/gltf.py      GLB reader/writer (numpy only)
src/mjchar/bones.py     bone-name normalisation and canonical humanoid table
src/mjchar/robots.py    robot profiles (G1), Menagerie discovery
src/mjchar/retarget.py  bind pose, robot IK, re-proportioning, skin binding
src/mjchar/mjcf.py      MjSpec assembly and output folder
src/mjchar/testrig.py   synthetic Mixamo/meshyrig-named test character
src/mjchar/demo.py      `mjchar demo`: PD stand + scripted routine; viewer, MP4/GIF/contact sheet
src/mjchar/locomotion.py  Walker: pretrained G1 walking policies in numpy, servo retuning, corrector
src/mjchar/commands.py  command sources: keyboard, gamepad, script, random, waypoints, One World intent
src/mjchar/walk.py      `mjchar walk`: viewer, headless, render
src/mjchar/walkbench.py `mjchar walk --bench`: tracking, falls under random commands, pushes
src/mjchar/policies/    the converted policy weights (.npz), their sources and licences
tools/import_policies.py  upstream checkpoints (ONNX, TorchScript) -> .npz, without torch
tools/make_skins.py     writes skins/ (--check: does it match what the code writes now)
skins/                  ready-made skins (SKN + texture), installed to share/mujoco-characters/skins/
examples/demo_g1.py     the same demo as a script
tests/                  unit and integration tests
recipes/                cvcpkg recipe (noarch and Windows bundles)
.github/workflows/      tests, packing, publishing to cvcpkg.org; llm-gate
```

## Licence

MIT (`LICENSE`). Scenes written by `mjchar skin` include the Unitree G1 model
and meshes from MuJoCo Menagerie, which carry their own BSD-3-Clause licence;
`mjchar skin` copies it into the output folder.

The walking policies in `src/mjchar/policies/` are converted from Unitree
Robotics' unitree_rl_gym (BSD-3-Clause) and unitree_rl_lab (Apache-2.0) and
Google DeepMind's MuJoCo Playground (Apache-2.0); their licences are next to
them and `src/mjchar/policies/README.md` lists the sources.
