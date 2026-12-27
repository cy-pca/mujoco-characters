"""Rough and sloped terrain for training: a grid of square tiles, one height field.

Rows are difficulty levels (0 easiest), columns are kinds of ground. A robot starts near the centre
of a tile and walks off it in whatever direction it is told; the curriculum (env.py) moves it a
row harder when it walked far, and a row easier when it fell or fell short, as legged_gym does.

Each tile is built around a flat start pad at its centre, so a robot starts standing level:
- flat: nothing (a little noise from level 3);
- slope_hill / slope_pit: a pyramid, the centre its top (walking out goes down) or its bottom;
- rough_hill / rough_pit: the same with random bumps on it;
- bumps: uniform random heights, smoothed over a few cells (gravel to rubble);
- waves: crossed sine waves (rolling ground);
- blocks: random rectangular blocks up and down (kerbs, rocks);
- steps_hill / steps_pit: a stepped pyramid of low steps.

Every tile's edge is at height 0, so tiles meet each other and the border without a cliff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Grid

KINDS = ["flat", "slope_hill", "slope_pit", "rough_hill", "rough_pit", "bumps", "bumps", "waves",
         "blocks", "steps_hill", "steps_pit", "flat"]


@dataclass
class TerrainSpec:
    levels: int = 10
    kinds: tuple = tuple(KINDS)
    tile: float = 8.0  # m
    border: float = 6.0  # m of flat ground around the tiles
    # m per cell. MuJoCo collides the feet (5 mm spheres) with each cell's two triangles as
    # prisms; near cell edges their side faces snag a foot, the more the finer the cells (MuJoCo
    # Warp more than MuJoCo): at 0.05 m the pretrained walk falls within seconds on flat ground.
    # libcvc's own height-field tests use 0.5 m.
    res: float = 0.25
    pad: float = 1.0  # m, the flat start pad's half-width at a tile's centre
    max_slope: float = 0.30  # rad (17 degrees) at the hardest level
    max_bump: float = 0.05  # m, half the peak-to-peak of the hardest bumps
    max_wave: float = 0.12  # m
    max_block: float = 0.10  # m
    max_step: float = 0.10  # m
    step_width: float = 0.50  # m
    seed: int = 0


class Terrain:
    def __init__(self, spec: TerrainSpec = TerrainSpec()):
        self.spec = s = spec
        rng = np.random.default_rng(s.seed)
        n = int(round(s.tile / s.res))  # cells per tile side
        b = int(round(s.border / s.res))
        rows = s.levels * n + 2 * b + 1
        cols = len(s.kinds) * n + 2 * b + 1
        h = np.zeros((rows, cols))
        self.difficulty = np.zeros(s.levels)
        for lvl in range(s.levels):
            d = (lvl + 1) / s.levels
            self.difficulty[lvl] = d
            for k, kind in enumerate(s.kinds):
                tile = self._tile(kind, d, n, rng)
                r0 = b + lvl * n
                c0 = b + k * n
                h[r0:r0 + n + 1, c0:c0 + n + 1] = tile
        # x along columns, y along rows; the map's corner at the origin less the border.
        self.grid = Grid(h, x0=-s.border, y0=-s.border, dx=s.res, dy=s.res)
        self._n = n

    def origin(self, level, kind):
        """The centre of tile (LEVEL, KIND) (arrays of ints), its x, y and ground height."""
        s = self.spec
        x = (np.asarray(kind) + 0.5) * s.tile
        y = (np.asarray(level) + 0.5) * s.tile
        return x, y, self.grid.height(x, y)

    def height(self, x, y):
        return self.grid.height(x, y)

    def _tile(self, kind: str, d: float, n: int, rng) -> np.ndarray:
        s = self.spec
        half = 0.5 * s.tile
        c = np.arange(n + 1) * s.res - half  # cell coordinates about the centre
        X, Y = np.meshgrid(c, c)
        cheb = np.maximum(np.abs(X), np.abs(Y))  # distance from the centre along the faces
        # From the tile's edge in to the pad: 0 at the edge, half - pad at the pad. Pyramids are
        # built on it, so every tile's edge is at 0 and tiles meet the border and each other level.
        r = np.clip(half - np.maximum(cheb, s.pad), 0.0, None)
        # Bumps fade out at the edge (over 0.5 m) and into the start pad (over 0.3 m).
        fade = np.clip((half - cheb) / 0.5, 0.0, 1.0) * np.clip((cheb - s.pad) / 0.3, 0.0, 1.0)
        sign = 1.0 if kind.endswith("hill") else -1.0
        z = np.zeros_like(X)
        if kind == "flat":
            if d > 0.3:
                z = self._noise(n, 0.01 * d, 2, rng) * fade
        elif kind in ("slope_hill", "slope_pit", "rough_hill", "rough_pit"):
            z = sign * np.tan(s.max_slope * d) * r
            if kind.startswith("rough"):
                z = z + self._noise(n, 0.5 * s.max_bump * d + 0.005, 1, rng) * fade
        elif kind == "bumps":
            z = self._noise(n, s.max_bump * d + 0.005, rng.integers(0, 2), rng) * fade
        elif kind == "waves":
            a = s.max_wave * d
            k1, k2 = rng.uniform(0.6, 1.6, 2)
            p1, p2 = rng.uniform(0, 2 * np.pi, 2)
            z = 0.5 * a * (np.sin(k1 * X + p1) + np.sin(k2 * Y + p2)) * fade
        elif kind == "blocks":
            hmax = s.max_block * d + 0.01
            for _ in range(int(60 + 40 * d)):
                w, l = rng.uniform(0.3, 1.2, 2)
                cx, cy = rng.uniform(-half, half, 2)
                m = (np.abs(X - cx) < 0.5 * w) & (np.abs(Y - cy) < 0.5 * l) & (cheb > s.pad)
                m &= cheb < half - 0.3
                z[m] = rng.uniform(-hmax, hmax)
        elif kind in ("steps_hill", "steps_pit"):
            step = s.max_step * d + 0.01
            z = sign * step * np.floor(r / s.step_width)
        else:
            raise ValueError(f"unknown terrain kind {kind!r}")
        return z

    def _noise(self, n: int, amp: float, smooth: int, rng) -> np.ndarray:
        z = rng.uniform(-amp, amp, (n + 1, n + 1))
        for _ in range(int(smooth)):
            z = 0.25 * (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1)
                        + np.roll(z, -1, 1)) * 0.5 + 0.5 * z
        # Smoothing shrinks the range; bring it back to +- amp.
        m = np.abs(z).max()
        return z * (amp / m) if m > 0 else z
