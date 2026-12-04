"""Where a walker's velocity commands come from: a user, a script, or a program.

Every source is a callable ``source(t, walker, data) -> (vx, vy, wz) | None``
called once per control period (None keeps the current command), so the viewer
loop, the renderer and the benchmark drive the robot the same way. A program
that wants to steer the robot itself can skip sources and call
``walker.set_command(vx, vy, wz)`` directly.

    Keyboard   arrow keys / numpad in mujoco.viewer (user avatar)
    Gamepad    first GLFW gamepad: left stick moves, right stick turns
    Script     timed segments, from JSON or the built-in tour
    Random     random commands held for a few seconds (soak testing)
    Waypoints  walk through (x, y) points: a minimal nav-driven source
    Intent     Ariadne One World avatar intent: world-frame move + facing yaw
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# GLFW key codes (mujoco.viewer passes them to key_callback).
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_INSERT, KEY_DELETE, KEY_HOME = 260, 261, 268
KP_0, KP_2, KP_4, KP_5, KP_6, KP_7, KP_8, KP_9 = 320, 322, 324, 325, 326, 327, 328, 329

KEY_HELP = (
    "Up/Down or numpad 8/2: faster/slower forward\n"
    "Left/Right or numpad 4/6: turn left/right\n"
    "Insert/Delete or numpad 7/9: step left/right\n"
    "Home or numpad 5/0: stop"
)


class Keyboard:
    """Throttle-style keys: each press nudges the command, Home stops.

    mujoco.viewer reports key presses but not releases, so holding a key to walk
    is not possible; letters are left alone because the viewer uses them.
    """

    def __init__(self, step=(0.1, 0.1, 0.2)):
        self.step = np.asarray(step, float)
        self.cmd = np.zeros(3)
        self.lock = threading.Lock()
        self.dirty = True
        self.bindings = {
            KEY_UP: (0, +1), KP_8: (0, +1), KEY_DOWN: (0, -1), KP_2: (0, -1),
            KEY_INSERT: (1, +1), KP_7: (1, +1), KEY_DELETE: (1, -1), KP_9: (1, -1),
            KEY_LEFT: (2, +1), KP_4: (2, +1), KEY_RIGHT: (2, -1), KP_6: (2, -1),
        }

    def key(self, keycode: int) -> None:
        """mujoco.viewer key_callback (runs on the viewer's thread)."""
        with self.lock:
            if keycode in (KEY_HOME, KP_5, KP_0):
                self.cmd[:] = 0.0
            elif keycode in self.bindings:
                axis, sign = self.bindings[keycode]
                self.cmd[axis] = round(self.cmd[axis] + sign * self.step[axis], 3)
            else:
                return
            self.dirty = True

    def __call__(self, t, walker, data):
        with self.lock:
            if not self.dirty:
                return None
            self.dirty = False
            # keep the keyboard's state inside what the walker accepts, so a press
            # in the other direction always takes effect at once
            self.cmd = walker.set_command(*self.cmd).copy()
            return tuple(self.cmd)


class Gamepad:
    """First connected GLFW gamepad (Xbox layout): left stick moves, right stick turns.

    Uses pyGLFW (cvcpkg glfw-cp312). Not tested with real hardware.
    """

    def __init__(self, max_cmd=(1.0, 0.5, 1.0), deadzone=0.12):
        import glfw

        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        self.jid = next((j for j in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1)
                         if glfw.joystick_present(j) and glfw.joystick_is_gamepad(j)), None)
        if self.jid is None:
            raise RuntimeError("no gamepad found")
        self.name = glfw.get_gamepad_name(self.jid)
        self.max = np.asarray(max_cmd, float)
        self.deadzone = deadzone

    def _axis(self, v: float) -> float:
        return 0.0 if abs(v) < self.deadzone else (v - np.sign(v) * self.deadzone) / (1 - self.deadzone)

    def __call__(self, t, walker, data):
        st = self.glfw.get_gamepad_state(self.jid)
        if not st:
            return None
        ax = st.axes
        g = self.glfw
        lx, ly = self._axis(ax[g.GAMEPAD_AXIS_LEFT_X]), self._axis(ax[g.GAMEPAD_AXIS_LEFT_Y])
        rx = self._axis(ax[g.GAMEPAD_AXIS_RIGHT_X])
        return (-ly * self.max[0], -lx * self.max[1], -rx * self.max[2])  # stick up is -y


@dataclass
class Script:
    """Timed command segments: ``[{"seconds": 3, "vx": 0.5, "vy": 0, "wz": 0}, ...]``."""

    segments: list[dict]
    loop: bool = False

    @property
    def duration(self) -> float:
        return float(sum(s["seconds"] for s in self.segments))

    @classmethod
    def load(cls, path: str | Path) -> "Script":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(doc, list):
            return cls(doc)
        return cls(doc["segments"], bool(doc.get("loop", False)))

    def at(self, t: float) -> tuple[float, float, float]:
        if self.loop and self.duration > 0:
            t = t % self.duration
        for s in self.segments:
            if t < s["seconds"]:
                return (float(s.get("vx", 0.0)), float(s.get("vy", 0.0)), float(s.get("wz", 0.0)))
            t -= s["seconds"]
        return (0.0, 0.0, 0.0)

    def label(self, t: float) -> str:
        if self.loop and self.duration > 0:
            t = t % self.duration
        for s in self.segments:
            if t < s["seconds"]:
                return s.get("label", "")
            t -= s["seconds"]
        return "done"

    def __call__(self, t, walker, data):
        return self.at(t)


# A one-minute tour of what the walker can do (each speed inside every bundled policy's range
# except g1-rllab's turns, which it clips to 0.2 rad/s).
TOUR = Script([
    {"seconds": 2.0, "label": "stand"},
    {"seconds": 5.0, "vx": 0.5, "label": "walk forward 0.5 m/s"},
    {"seconds": 5.0, "vx": 1.0, "label": "walk forward 1.0 m/s"},
    {"seconds": 4.0, "vx": 0.5, "wz": 0.6, "label": "curve left"},
    {"seconds": 4.0, "vx": 0.5, "wz": -0.6, "label": "curve right"},
    {"seconds": 4.0, "wz": 0.8, "label": "turn in place left"},
    {"seconds": 4.0, "vy": 0.3, "label": "side-step left"},
    {"seconds": 4.0, "vy": -0.3, "label": "side-step right"},
    {"seconds": 4.0, "vx": -0.4, "label": "walk backward"},
    {"seconds": 4.0, "wz": -0.8, "label": "turn in place right"},
    {"seconds": 5.0, "vx": 0.7, "vy": 0.2, "wz": -0.3, "label": "diagonal arc"},
    {"seconds": 3.0, "label": "stop"},
])


@dataclass
class Random:
    """Random commands from the walker's command box, each held for `hold` seconds."""

    seed: int = 0
    hold: tuple[float, float] = (1.0, 5.0)
    p_zero: float = 0.15
    _rng: np.random.Generator = field(init=False, repr=False)
    _next: float = field(default=0.0, init=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def __call__(self, t, walker, data):
        if t < self._next:
            return None
        self._next = t + self._rng.uniform(*self.hold)
        r = walker.policy.ranges
        if self._rng.random() < self.p_zero:
            return (0.0, 0.0, 0.0)
        return tuple(self._rng.uniform(r[:, 0], r[:, 1]))


def from_intent(move_xy, yaw: float, heading: float, k_yaw: float = 2.0, max_wz: float = 1.0):
    """An Ariadne One World avatar intent -> (vx, vy, wz) for the walker.

    One World's ``avatar_intent`` (libcvc ``inc/cvc/ariadne/avatar_sim.h``) carries
    ``move``, the desired velocity in m/s in the world frame, and ``yaw``, the
    absolute facing in radians about +Z from +X (not a turn rate). The move is
    rotated into the robot's heading frame, and the turn rate is a clamped P
    controller on the wrapped error between the intent's facing and the robot's.
    """
    c, s = np.cos(heading), np.sin(heading)
    mx, my = float(move_xy[0]), float(move_xy[1])
    err = (yaw - heading + np.pi) % (2 * np.pi) - np.pi
    return (c * mx + s * my, -s * mx + c * my, float(np.clip(k_yaw * err, -max_wz, max_wz)))


@dataclass
class Intent:
    """Drive the walker with One World-style intents: set ``move`` (world m/s) and ``yaw`` (rad)."""

    move: tuple[float, float] = (0.0, 0.0)
    yaw: float | None = None  # None: keep facing where the robot faces now
    k_yaw: float = 2.0

    def __call__(self, t, walker, data):
        h = walker.heading(data)
        return from_intent(self.move, h if self.yaw is None else self.yaw, h, self.k_yaw, walker.policy.ranges[2, 1])


@dataclass
class Waypoints:
    """Walk through world (x, y) points, turning toward each; stops at the last one.

    The robot walks forward at `speed`, slowing while it turns, and turns at
    `k_turn` times the heading error. A stand-in for a planner: anything that
    produces (vx, vy, wz) can drive the walker the same way.
    """

    points: list[tuple[float, float]]
    speed: float = 0.6
    k_turn: float = 1.5
    reach: float = 0.3
    loop: bool = False
    index: int = 0

    def __call__(self, t, walker, data):
        if self.index >= len(self.points):
            return (0.0, 0.0, 0.0)
        pos = data.qpos[walker.root_q:walker.root_q + 2]
        goal = np.asarray(self.points[self.index], float)
        delta = goal - pos
        dist = float(np.hypot(*delta))
        if dist < self.reach:
            self.index += 1
            if self.loop and self.index >= len(self.points):
                self.index = 0
            return self(t, walker, data)
        err = float(np.arctan2(delta[1], delta[0]) - walker.heading(data))
        err = (err + np.pi) % (2 * np.pi) - np.pi
        wz = float(np.clip(self.k_turn * err, -1.0, 1.0))
        vx = self.speed * max(0.0, np.cos(err)) ** 2 * min(1.0, dist / 0.8)
        return (vx, 0.0, wz)

    @staticmethod
    def parse(text: str) -> list[tuple[float, float]]:
        """'1,0 2,2 0,2' or '1,0;2,2;0,2' -> [(1, 0), (2, 2), (0, 2)]."""
        pts = []
        for tok in text.replace(";", " ").split():
            x, y = tok.split(",")
            pts.append((float(x), float(y)))
        return pts
