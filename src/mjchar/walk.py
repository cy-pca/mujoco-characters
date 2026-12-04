"""Walk the G1 on velocity commands: keyboard, gamepad, script, random or waypoints.

  mjchar walk                                  # Menagerie G1, viewer, keyboard
  mjchar walk out/g1_testrig/unitree_g1_testrig.xml   # a character from `mjchar skin`
  mjchar walk --script tour                    # the built-in one-minute tour
  mjchar walk --script moves.json --headless   # no window; prints stats as JSON
  mjchar walk --goto "2,0 2,2 0,2 0,0"         # walk through waypoints
  mjchar walk --random 7 --seconds 300 --headless
  mjchar walk --script tour --render out/      # MP4 (needs ffmpeg), GIF, stills
  mjchar walk --bench out/bench.json           # tracking, falls, pushes

Commands are (vx, vy, wz): forward and leftward speed in m/s and yaw rate in
rad/s, in the robot's heading frame. They are clipped to the policy's trained
range and ramped, so a step in the command becomes a short acceleration.

Keyboard (viewer): Up/Down or numpad 8/2 speed up/slow down, Left/Right or
numpad 4/6 turn, Insert/Delete or numpad 7/9 step sideways, Home or numpad 5/0
stop. Each press changes the command by 0.1 m/s or 0.2 rad/s.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from . import commands as C
from . import locomotion as L
from .walk_args import add_walk_arguments

RECOVER_AFTER = 1.0  # s on the ground before the robot is stood up again


def _load(scene: Path | None):
    if scene is None:
        from .walkbench import default_scene

        scene = default_scene()
    model = mujoco.MjModel.from_xml_path(str(scene))
    meta_path = Path(scene).with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return Path(scene), model, meta


def _source(a, model):
    if a.script:
        return C.TOUR if a.script == "tour" else C.Script.load(a.script)
    if a.random is not None:
        return C.Random(seed=a.random)
    if a.goto:
        return C.Waypoints(C.Waypoints.parse(a.goto))
    if a.gamepad:
        try:
            pad = C.Gamepad()
        except (ImportError, RuntimeError) as e:
            raise SystemExit(f"mjchar walk --gamepad: {e}")
        print(f"gamepad: {pad.name}")
        return pad
    return None


class Session:
    """A walker plus its command source, stepping one control period at a time."""

    def __init__(self, model, policy, correct, source):
        self.model = model
        self.walker = L.Walker(model, policy, correct=correct)
        self.data = mujoco.MjData(model)
        self.source = source
        self.walker.reset(self.data)
        self.t = 0.0
        self.down_since = None
        self.falls = []
        self.track = []  # (t, target, measured)
        self.path = 0.0
        self._prev = self.data.qpos[self.walker.root_q:self.walker.root_q + 2].copy()

    def step(self) -> None:
        w, d = self.walker, self.data
        if self.source is not None:
            c = self.source(self.t, w, d)
            if c is not None:
                w.set_command(*c)
        w.step(d)
        self.t += w.policy.ctrl_dt
        self.track.append((self.t, w.target.copy(), w.measured(d)))
        xy = d.qpos[w.root_q:w.root_q + 2]
        self.path += float(np.hypot(*(xy - self._prev)))
        self._prev = xy.copy()
        if w.fallen(d):
            if self.down_since is None:
                self.down_since = self.t
                self.falls.append(round(self.t, 2))
            elif self.t - self.down_since > RECOVER_AFTER:
                target = w.target.copy()
                w.reset(d, xy.copy(), w.heading(d))
                w.target[:] = target
                self.down_since = None
                self._prev = d.qpos[w.root_q:w.root_q + 2].copy()

    def smoothed(self, window: float = 1.0) -> np.ndarray:
        """Measured velocity averaged over the last `window` seconds (the pelvis sways and
        twists with every step, so the instantaneous value swings around the mean)."""
        n = max(1, int(round(window / self.walker.policy.ctrl_dt)))
        rows = self.track[-n:]
        return np.mean([r[2] for r in rows], 0) if rows else np.zeros(3)

    def stats(self) -> dict:
        n = int(round(1.0 / self.walker.policy.ctrl_dt))
        err = []
        for i in range(n, len(self.track), n // 2):  # 1 s windows, half overlapping, target held
            win = self.track[i - n:i]
            if win[0][0] > 2.0 and np.allclose(win[0][1], win[-1][1]):
                err.append(np.mean([r[2] for r in win], 0) - win[-1][1])
        err = np.array(err)
        return {
            "policy": self.walker.policy.name, "correct": self.walker.corrector is not None,
            "seconds": round(self.t, 2), "falls": len(self.falls), "fall_times_s": self.falls,
            "path_m": round(self.path, 2),
            "final_xy": self.data.qpos[self.walker.root_q:self.walker.root_q + 2].round(3).tolist(),
            "final_heading_rad": round(self.walker.heading(self.data), 3),
            # over 1 s windows in which the command did not change
            "mean_abs_error_vx_vy_wz": np.abs(err).mean(0).round(3).tolist() if len(err) else None,
        }

    def hud(self) -> tuple[str, str]:
        w = self.walker
        m = self.smoothed()
        left = "policy\ncommand vx vy wz\nmeasured (1 s mean)\nfalls\n\n" + C.KEY_HELP.replace(": ", "\n  ")
        right = (f"{w.policy.name}{' + correction' if w.corrector else ''}\n"
                 f"{w.target[0]:+.2f} {w.target[1]:+.2f} {w.target[2]:+.2f}\n"
                 f"{m[0]:+.2f} {m[1]:+.2f} {m[2]:+.2f}\n{len(self.falls)}\n")
        return left, right


def run_viewer(sess: Session, meta: dict, keyboard: C.Keyboard | None, show_robot: bool, seconds: float | None):
    import mujoco.viewer

    import threading

    m, d = sess.model, sess.data
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(m, d, key_callback=keyboard.key if keyboard else None) as v:
        ui_threads = [t for t in threading.enumerate() if t not in before]
        if meta and not show_robot:
            for g in meta.get("hide_geom_groups", [2]):
                v.opt.geomgroup[g] = 0
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 3.5, -15.0, 135.0
        start = time.time()
        sim0 = sess.t
        next_hud = 0.0
        while v.is_running():
            if seconds is not None and sess.t - sim0 >= seconds:
                break
            sess.step()
            if time.time() >= next_hud:  # set_texts waits for a frame (~70 ms here): 2 Hz is plenty
                left, right = sess.hud()
                v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
                next_hud = time.time() + 0.5
            with v.lock():
                v.cam.lookat[:] = d.xpos[sess.walker.pelvis] + np.array([0.0, 0.0, -0.1])
            v.sync()
            lag = (sess.t - sim0) - (time.time() - start)  # real time
            if lag > 0:
                time.sleep(lag)
    # close() only asks the viewer's (daemon) thread to stop; let it finish its frame, or the
    # interpreter can exit under it (a segfault at exit, seen about one run in three on Windows).
    for t in ui_threads:
        t.join(timeout=5.0)


def render(sess: Session, seconds: float, out_dir: Path, meta: dict, stem: str = "g1_walk", size=(960, 540), fps=30,
           gif_fps=8, gif_width=400):
    """Chase-camera MP4 and GIF with the command and measured velocity on screen, plus stills."""
    import subprocess

    from PIL import Image, ImageDraw

    from .demo import _ffmpeg

    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = size
    m, d = sess.model, sess.data
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)  # Menagerie's scene asks for 640x480
    m.vis.global_.offheight = max(m.vis.global_.offheight, H)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.2, -14.0, 135.0
    opt = mujoco.MjvOption()
    for g in (meta.get("hide_geom_groups", [2]) if meta else []):
        opt.geomgroup[g] = 0
    ff = _ffmpeg()
    enc = None
    mp4 = out_dir / f"{stem}.mp4"
    if ff:
        enc = subprocess.Popen(
            [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
             "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(mp4)],
            stdin=subprocess.PIPE)
    gif, stills = [], []
    label = getattr(sess.source, "label", None)
    next_frame, k = 0.0, 0
    still_every = max(seconds / 8, 1.0)
    gif_size = (gif_width, round(gif_width * H / W))
    while sess.t < seconds:
        sess.step()
        if sess.t + 1e-9 < next_frame:
            continue
        next_frame += 1.0 / fps
        cam.lookat[:] = d.xpos[sess.walker.pelvis] + np.array([0.0, 0.0, -0.15])
        r.update_scene(d, cam, opt)
        im = Image.fromarray(r.render())
        w = sess.walker
        mv = sess.smoothed()
        t_cmd = sess.t - w.policy.ctrl_dt  # when this period's command was read
        txt = (f"t={sess.t:5.1f}s  {w.policy.name}  {label(t_cmd) if label else ''}\n"
               f"command          vx {w.target[0]:+.2f}  vy {w.target[1]:+.2f}  wz {w.target[2]:+.2f}\n"
               f"measured (1 s)   vx {mv[0]:+.2f}  vy {mv[1]:+.2f}  wz {mv[2]:+.2f}   falls {len(sess.falls)}")
        ImageDraw.Draw(im).multiline_text((10, 8), txt, fill=(255, 255, 255))
        if enc:
            enc.stdin.write(im.tobytes())
        if k % max(1, round(fps / gif_fps)) == 0:
            gif.append(im.resize(gif_size))
        if sess.t >= (len(stills) + 0.5) * still_every and len(stills) < 8:
            stills.append(im.resize((W // 2, H // 2)))
        k += 1
    outputs = []
    if enc:
        enc.stdin.close()
        enc.wait()
        outputs.append(mp4)
    if gif:
        picks = gif[:: max(1, len(gif) // 8)]
        mosaic = Image.new("RGB", (gif[0].width, gif[0].height * len(picks)))
        for i, f in enumerate(picks):
            mosaic.paste(f, (0, i * f.height))
        pal = mosaic.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in gif]
        p = out_dir / f"{stem}.gif"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=int(1000 / gif_fps), loop=0)
        outputs.append(p)
    if stills:
        sheet = Image.new("RGB", (stills[0].width * 2, stills[0].height * ((len(stills) + 1) // 2)))
        for i, s in enumerate(stills):
            sheet.paste(s, ((i % 2) * s.width, (i // 2) * s.height))
        p = out_dir / f"{stem}_contact_sheet.png"
        sheet.save(p)
        outputs.append(p)
    return outputs


def run(a: argparse.Namespace) -> int:
    scene, model, meta = _load(a.scene)
    if a.bench:
        from . import walkbench

        walkbench.run(scene, a.policy, a.correct, a.minutes, a.bench)
        return 0
    source = _source(a, model)
    keyboard = None
    if source is None and not (a.headless or a.render):
        keyboard = source = C.Keyboard()
    seconds = a.seconds
    if seconds is None and isinstance(source, C.Script) and not source.loop:
        seconds = source.duration
    if seconds is None and (a.headless or a.render):
        seconds = 60.0
    sess = Session(model, a.policy, a.correct, source)
    if a.render:
        stem = "g1_walk" if a.scene is None else f"{scene.stem}_walk"
        for o in render(sess, seconds, a.render, meta, stem):
            print(f"wrote {o}")
        print(json.dumps(sess.stats()))
    elif a.headless:
        while sess.t < seconds - 1e-9:
            sess.step()
        print(json.dumps(sess.stats()))
    else:
        if keyboard:
            print("keyboard:\n" + C.KEY_HELP)
        run_viewer(sess, meta, keyboard, a.show_robot, seconds)
        print(json.dumps(sess.stats()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mjchar walk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_walk_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
