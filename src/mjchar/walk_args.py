"""``mjchar walk`` options, kept apart so that parsing the command line does not import MuJoCo."""

from __future__ import annotations

import argparse
from pathlib import Path

# The bundled policies (mjchar.locomotion.POLICIES; a test keeps the two in step).
POLICY_NAMES = ("g1-rlgym", "g1-rough", "g1-arms", "g1-rllab", "g1-playground")
DEFAULT_POLICY = "g1-rlgym"


def add_walk_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("scene", nargs="?", type=Path,
                    help="MJCF with the Menagerie G1 (default: Menagerie's unitree_g1/scene.xml); "
                         "a scene from `mjchar skin` walks the character")
    ap.add_argument("--policy", default=DEFAULT_POLICY, choices=POLICY_NAMES,
                    help=f"walking policy (default: {DEFAULT_POLICY})")
    cor = ap.add_mutually_exclusive_group()
    cor.add_argument("--correct", dest="correct", action="store_true", default=None,
                     help="add the tracking-error integrator to the commands (default for g1-rlgym, g1-rough, g1-arms, g1-playground)")
    cor.add_argument("--no-correct", dest="correct", action="store_false",
                     help="feed commands to the policy as they are (default for g1-rllab)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--script", help="JSON command script, or 'tour' for the built-in one")
    src.add_argument("--random", type=int, metavar="SEED", help="random commands with this seed")
    src.add_argument("--goto", metavar="POINTS", help="waypoints 'x,y x,y ...' (world metres)")
    src.add_argument("--gamepad", action="store_true", help="drive with the first GLFW gamepad")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="no window: simulate and print stats as JSON")
    mode.add_argument("--render", type=Path, metavar="DIR", help="write an MP4 (needs ffmpeg), a GIF and stills")
    mode.add_argument("--bench", type=Path, metavar="JSON", help="measure tracking, falls and push recovery")
    ap.add_argument("--seconds", type=float, help="how long to run (default: the script's length, 60 s "
                    "headless or rendered, until closed in the viewer)")
    ap.add_argument("--minutes", type=float, default=10.0, help="--bench: minutes of random commands (default 10)")
    ap.add_argument("--show-robot", action="store_true", help="viewer: draw the robot under a character skin")
