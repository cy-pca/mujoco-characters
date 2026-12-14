# Ready-made skins

Skins the package installs to `share/mujoco-characters/skins/`. Each is a character bound to the
Unitree G1 as MuJoCo's SKN file (what `mjchar skin` writes beside its scene), with its base-colour
texture. MuJoCo loads one as a `<skin file="...">`; a program without MuJoCo can pose it on the
G1's bodies with linear blend skinning. libcvc draws an Ariadne `humanoid@1` avatar with one when
its archetype names it (`skin: {file: g1_mannequin.skn, texture: g1_mannequin.png}`), finding the
files by name here.

| Files | What |
| --- | --- |
| `g1_mannequin.skn`, `g1_mannequin.png` | The synthetic test rig (`mjchar testrig`, default template and pose: striped shirt, trousers, a face) bound to the G1. 5704 vertices, 10592 faces, 16 bones. |

The files are generated, not drawn: `tools/make_skins.py` writes them, and
`tools/make_skins.py --check` (also a unit test) fails when the code would now write a different
skin. Everything in them is made by this package, except the bones' bind poses, which are the G1's
bodies from mujoco-menagerie (BSD-3-Clause, Unitree Robotics): `LICENSE.unitree_g1`.
