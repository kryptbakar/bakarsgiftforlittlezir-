from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
LOOP_SECONDS = 11.0
BACKGROUND = (5, 5, 5)
SEED = 11

INTRO_SECONDS = 4.0
REVEAL_SOFTNESS = 0.55
MIST_COLOR = (128, 134, 172)
MIST_DENSITY = 0.95
MOTE_COUNT = 70
MOTE_SIZE = 18
MOTE_COLOR = (255, 226, 178)
MOTE_LIGHT = 0.75

WIND = 1.0
SWING_ANGLE = 13.0
SWING_CYCLES = 3
CAMERA_SWAY = 4.0
RIPPLE = 1.0
FALLING_LEAVES = 16

STRAND_COUNT = 1500
GRASS_COUNT = 2600

CHAR_SIZE = 13
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.36
BRIGHTNESS = 1.22

LEAF_DARK, LEAF_MID, LEAF_LIGHT = (12, 40, 22), (78, 136, 44), (206, 222, 96)
BARK_DARK, BARK_MID, BARK_LIGHT = (40, 26, 18), (112, 76, 48), (206, 150, 98)
WOOD_DARK, WOOD_LIGHT = (126, 72, 34), (236, 168, 96)
ROPE_COLOR = (226, 200, 150)
GRASS_DARK, GRASS_LIGHT = (30, 66, 26), (128, 160, 58)
MUD_COLOR = (98, 74, 50)
WATER_DEEP, WATER_LIGHT = (8, 62, 112), (66, 158, 208)
SUN_COLOR = (255, 214, 140)
HILL_FAR, HILL_NEAR = (92, 84, 112), (38, 54, 66)
SKY = ((0.00, (236, 158, 96)), (0.09, (204, 122, 92)), (0.22, (134, 112, 138)),
       (0.42, (66, 98, 150)), (0.70, (30, 54, 100)))

USERNAME = "halilcolak.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"

CAMERA_DISTANCE = 11.0
CAMERA_HEIGHT = 1.7
VIEW_WIDTH = 6.5
HORIZON = 0.655


SKY_M, HILL_M, WATER_M, GLINT_M, LAND_M, LEAF_M, BARK_M, WOOD_M, ROPE_M = range(9)
TOKENS = (
    ("  .   :  ", " .  ;  : ", "; = : + "),
    (";:", "=;:", "hill()"),
    ("- = ", "-=~=", "wave=sin()"),
    ("=+*", "*+=", "01*{}"),
    (";:,;", "grow();", "grass{}"),
    (";(;)", "leaf(){}", "sway()leaf{}"),
    ("[|]:", "bark[]|", "def tree[]"),
    ("[=]", "wood[]", "swing[]"),
    ("|", "|", "|"),
)
TOKENS = tuple(tuple(t if m == SKY_M else t.replace(" ", "") or " " for t in group)
               if m not in (SKY_M, WATER_M) else group for m, group in enumerate(TOKENS))

TAU = math.tau
SUN_AZIMUTH = 0.115
SUN_HEIGHT = 0.085
SUN_DIR = np.array([0.62, 0.50, 0.25]) / np.linalg.norm([0.62, 0.50, 0.25])
SWING_LEFT, SWING_RIGHT = 0.50, 0.71
SEAT_HEIGHT = 1.05


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp3(a, b, c, t) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return np.stack([np.interp(t, (0, 0.5, 1), (a[k], b[k], c[k])) for k in range(3)],
                    axis=-1).astype(np.float32)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def land_height(x, z):
    q = np.sqrt(((x + 3.9) / 4.2) ** 2 + ((z - 0.2) / 2.5) ** 2)
    q = q + 0.035 * np.sin(2.3 * x + 1.1 * z) + 0.025 * np.sin(4.1 * x - 3.3 * z + 1.0)
    return 0.55 * np.tanh(2.4 * (1.0 - q))


class Points:
    def __init__(self):
        self.parts: list[tuple[np.ndarray, ...]] = []

    def add(self, pos, color, material, anchor=None, flex=None, phase=None):
        n = len(pos)
        self.parts.append((
            np.asarray(pos, np.float32),
            np.broadcast_to(np.asarray(color, np.float32), (n, 3)),
            np.full(n, material, np.int8),
            np.asarray(pos if anchor is None else anchor, np.float32),
            np.zeros(n, np.float32) if flex is None else np.asarray(flex, np.float32),
            np.zeros(n, np.float32) if phase is None else np.asarray(phase, np.float32)))

    def build(self):
        return tuple(np.concatenate(c) for c in zip(*self.parts))


def tube(path: np.ndarray, radius: np.ndarray, spacing: float, rough: float = 0.0):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    dist = np.concatenate([[0], np.cumsum(seg)])
    n = max(3, int(dist[-1] / spacing))
    m = max(5, int(TAU * radius.max() / spacing))
    s = np.linspace(0, dist[-1], n)
    center = np.stack([np.interp(s, dist, path[:, k]) for k in range(3)], axis=1)
    r = np.interp(s, dist, radius)
    tangent = normalize(np.gradient(center, axis=0))
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangent[:, 2].mean()) < 0.8 else np.array([1.0, 0, 0])
    side = normalize(np.cross(tangent, ref))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)
    ca, sa = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
    nrm = side[:, None] * ca + up[:, None] * sa
    bump = 1.0 + rough * np.sin(7 * a[None] + 2.2 * s[:, None]) * np.sin(3 * a[None] - 1.3 * s[:, None])
    pos = center[:, None] + nrm * (r[:, None] * bump)[..., None]
    return (pos.reshape(-1, 3), nrm.reshape(-1, 3), np.tile(a, n), np.repeat(s, m))


def bark_color(nrm, angle, along, rng):
    light = 0.30 + 0.62 * np.maximum(nrm @ SUN_DIR, 0) + 0.14 * np.maximum(nrm[:, 2], 0)
    ridge = np.sin(9 * angle + 1.6 * np.sin(3.1 * along) + 0.8 * along)
    return ramp3(BARK_DARK, BARK_MID, BARK_LIGHT,
                 light + 0.17 * ridge + rng.normal(0, 0.03, len(angle)))


def build_tree(points: Points, rng, noise, spacing: float) -> np.ndarray:
    def wood(path, radius, rough=0.0):
        pos, nrm, angle, along = tube(path, radius, spacing, rough)
        keep = pos[:, 1] > land_height(pos[:, 0], pos[:, 2]) - 0.03
        points.add(pos[keep], bark_color(nrm, angle, along, noise)[keep], BARK_M)

    trunk = bezier([(-1.70, 0.25, 0), (-2.05, 1.7, 0.1), (-1.05, 2.4, 0.15), (-1.15, 4.0, 0.05)], 60)
    t = np.linspace(0, 1, 60)
    wood(trunk, 0.40 - 0.13 * t + 0.30 * np.exp(-t * 13), 0.10)
    for az in np.linspace(0, TAU, 7, endpoint=False) + 0.3:
        d = np.array([math.cos(az), 0, math.sin(az)])
        reach = rng.uniform(0.75, 1.15)
        root = trunk[2] + d * np.linspace(0.15, reach, 14)[:, None]
        root[:, 1] = land_height(root[:, 0], root[:, 2]) + np.linspace(0.26, -0.02, 14)
        wood(root, np.linspace(0.16, 0.04, 14), 0.1)

    swing_limb = bezier([trunk[46], (-0.35, 4.85, 0.35), (1.0, 5.15, 0.85), (3.0, 4.75, 1.55)], 50)
    limbs = [(swing_limb, 0.17, 0.045)]
    for i in range(12):
        az = TAU * (i + rng.uniform(-0.25, 0.25)) / 12
        d = np.array([math.cos(az), 0, 0.8 * math.sin(az)])
        reach, rise = rng.uniform(1.6, 3.0), rng.uniform(1.6, 3.7)
        start = trunk[rng.integers(47, 60)]
        limbs.append((bezier([start, start + d * reach * 0.25 + (0, rise * 0.75, 0),
                              start + d * reach * 0.75 + (0, rise * 1.15, 0),
                              start + d * reach + (0, rise * 0.72, 0)], 40),
                      rng.uniform(0.10, 0.16), 0.03))
    twigs = []
    for path, r0, r1 in limbs:
        wood(path, np.linspace(r0, r1, len(path)), 0.05)
        for k in range(7):
            start = path[int(len(path) * rng.uniform(0.35, 0.98)) - 1]
            az = rng.uniform(0, TAU)
            d = np.array([math.cos(az), 0, math.sin(az)]) * rng.uniform(0.5, 1.25)
            twig = bezier([start, start + d * 0.35 + (0, 0.35, 0), start + d * 0.8 + (0, 0.32, 0),
                           start + d - (0, 0.15, 0)], 14)
            wood(twig, np.linspace(0.028, 0.010, 14))
            twigs.append(twig)

    paths = [p[len(p) // 3:] for p, _, _ in limbs] + twigs
    pick = rng.choice(len(paths), STRAND_COUNT, p=np.array(
        [7.0] + [2.5] * (len(limbs) - 1) + [1.0] * len(twigs))
        / (7.0 + 2.5 * (len(limbs) - 1) + len(twigs)))
    mid = 0.5 * (SWING_LEFT + SWING_RIGHT)
    swing_x = swing_limb[int(mid * 49), 0]
    for index in pick:
        path = paths[index]
        start = path[rng.integers(len(path))] + rng.normal(0, 0.05, 3)
        x, z = start[0], start[2]
        end = rng.uniform(0.7, 3.0)
        if abs(x - swing_x) < 0.95:
            end = rng.uniform(3.5, 4.6) if z > -0.2 else rng.uniform(3.0, 4.2)
        elif -2.15 < x < swing_x:
            end = rng.uniform(2.7, 4.2)
        elif x > swing_x:
            end = rng.uniform(0.35, 2.6)
        length = max(0.5, start[1] - end)
        n = max(6, int(length / (spacing * 1.5)))
        s = np.linspace(0, 1, n)
        az = rng.uniform(0, TAU)
        rise = rng.uniform(0.08, 0.42)
        bow = rng.uniform(0.08, 0.38) * (1 - np.exp(-4 * s))
        pos = np.stack([x + math.cos(az) * bow, start[1] + rise * np.sin(math.pi * np.minimum(s * length / 0.9, 1))
                        - length * s, z + math.sin(az) * bow], axis=1)
        leaf = noise.normal(0, 0.022, (n, 3)) + np.where(np.arange(n) % 2, 0.018, -0.018)[:, None] * [1, 0, 0]
        tone = (0.35 + 0.13 * z + 0.065 * (pos[:, 1] - 3.6) + 0.07 * (x - 0.3) + rng.normal(0, 0.19)
                + 0.10 * np.sin(s * length * 5 + az) + noise.normal(0, 0.07, n))
        points.add(pos + leaf, ramp3(LEAF_DARK, LEAF_MID, LEAF_LIGHT, tone), LEAF_M,
                   anchor=np.broadcast_to(start, (n, 3)),
                   flex=(s ** 1.4) * length * 0.075, phase=s * 1.5 + rng.normal(0, 0.25))
    return swing_limb


def build_shore(points: Points, rng) -> None:
    x = rng.uniform(-4.5, 0.6, GRASS_COUNT * 3)
    z = rng.uniform(-2.6, 2.9, GRASS_COUNT * 3)
    h = land_height(x, z)
    ok = np.flatnonzero(h > 0.015)[:GRASS_COUNT]
    for i in ok:
        reed = h[i] < 0.10 and rng.random() < 0.35
        tall = rng.uniform(0.28, 0.62) if reed else rng.uniform(0.07, 0.20)
        n = max(3, int(tall / 0.05))
        s = np.linspace(0, 1, n)
        lean = rng.normal(0, 0.35)
        pos = np.stack([x[i] + lean * tall * s ** 2, h[i] + tall * s, np.full(n, z[i])], axis=1)
        tone = 0.12 + 0.45 * s + rng.normal(0, 0.14) + 0.08 * z[i]
        points.add(pos, mix(rgb(GRASS_DARK), rgb(GRASS_LIGHT), np.clip(tone, 0, 1)), LAND_M,
                   anchor=np.broadcast_to(pos[0], (n, 3)), flex=s ** 2 * tall * 0.22,
                   phase=np.full(n, rng.normal(0, 0.4)))


def build_swing(limb: np.ndarray, spacing: float):
    a, b = (limb[int(t * (len(limb) - 1))] for t in (SWING_LEFT, SWING_RIGHT))
    pivot = 0.5 * (a + b)
    axis = normalize(np.array([b[0] - a[0], 0.0, b[2] - a[2]]))
    half = 0.5 * np.linalg.norm((b - a)[[0, 2]])
    push = np.array([-axis[2], 0.0, axis[0]])
    drop = pivot[1] - SEAT_HEIGHT
    step = spacing * 0.6
    pos, col, mat = [], [], []

    for sign, top in ((-1, a[1]), (1, b[1])):
        y = np.arange(-drop, top - pivot[1], step)
        pos.append(np.stack([np.full_like(y, sign * half), y, np.zeros_like(y)], axis=1))
        col.append(rgb(ROPE_COLOR) * (0.90 + 0.10 * np.sign(np.sin(y * 34)))[:, None])
        mat.append(np.full(len(y), ROPE_M))

    w, t, d = half + 0.16, 0.10, 0.17
    u = np.arange(-w, w, step)
    v, k = np.arange(-d, d + step, step), np.arange(-t, step, step)
    uu, vv = (g.ravel() for g in np.meshgrid(u, v))
    for y, shade in ((0.0, 1.0), (-t, 0.45)):
        pos.append(np.stack([uu, np.full_like(uu, y), vv], axis=1))
        grain = 0.5 + 0.5 * np.sin(vv * 60 + np.sin(uu * 5))
        col.append(mix(rgb(WOOD_DARK), rgb(WOOD_LIGHT), 0.55 + 0.45 * grain) * shade)
        mat.append(np.full(len(uu), WOOD_M))
    uu, kk = (g.ravel() for g in np.meshgrid(u, k))
    for z in (-d, d):
        pos.append(np.stack([uu, kk, np.full_like(uu, z)], axis=1))
        col.append(mix(rgb(WOOD_DARK), rgb(WOOD_LIGHT), 0.45 + 0.25 * np.sin(uu * 11 + kk * 40)))
        mat.append(np.full(len(uu), WOOD_M))
    local = np.concatenate(pos)
    local[sum(map(len, pos[:2])):, 1] -= drop
    return (pivot, axis, push, local.astype(np.float32),
            np.concatenate(col).astype(np.float32), np.concatenate(mat).astype(np.int8))


def branch_sway(anchor: np.ndarray, phase: float) -> np.ndarray:
    k = WIND * 0.0016 * np.maximum(anchor[:, 1] - 1.0, 0) ** 2
    dx = k * (np.sin(phase + 0.35 * anchor[:, 0]) + 0.4 * np.sin(2 * phase + 1.0))
    return np.stack([dx, np.zeros_like(dx), 0.5 * k * np.cos(phase + 0.5)], axis=1)


def sky_color(u: np.ndarray, v: np.ndarray, sun_u: float) -> tuple[np.ndarray, np.ndarray]:
    stops = [s[0] for s in SKY]
    color = np.stack([np.interp(v, stops, [s[1][k] for s in SKY]) for k in range(3)], axis=-1)
    az = u - sun_u
    cloud = (np.sin(7 * az + 46 * v + 1.2 * np.sin(5 * az)) + np.sin(3.1 * az - 71 * v + 2.0)) * 0.5
    cloud = smoothstep(0.35, 0.95, cloud) * smoothstep(0.05, 0.14, v) * smoothstep(0.62, 0.28, v)
    color = mix(color, np.array([232.0, 150.0, 120.0]), 0.34 * cloud)
    r = np.hypot(az, v - SUN_HEIGHT)
    color = mix(color, np.array(SUN_COLOR, float), 0.62 * np.exp(-(r / 0.085) ** 2))
    color = np.where((r < 0.030)[..., None], (255.0, 206.0, 112.0), color)
    material = np.where(r < 0.030, GLINT_M, SKY_M)
    far = 0.052 + 0.016 * np.sin(9 * az + 1) + 0.009 * np.sin(23 * az)
    near = 0.026 + 0.012 * np.sin(13 * az + 4) + 0.006 * np.sin(37 * az + 2)
    for height, tint in ((far, HILL_FAR), (near, HILL_NEAR)):
        hill = v < height
        color = np.where(hill[..., None], np.array(tint, float), color)
        material = np.where(hill, HILL_M, material)
    return color, material


WAVES = (
    (0.25, 0.55, 2, 1.0), (-0.5, 1.2, 3, 0.9), (0.9, 2.4, 4, 0.8),
    (-1.6, 4.6, 6, 0.7), (2.4, 8.5, 8, 0.55), (1.1, 14.0, 11, 0.45))


def wave_slope(x, z, row_depth, phase: float) -> np.ndarray:
    total = np.zeros_like(x)
    for i, (kx, kz, turns, amp) in enumerate(WAVES):
        visible = np.exp(-(kz * row_depth / 1.7) ** 2)
        total += amp * visible * np.sin(kx * x + kz * z + turns * phase + 1.7 * i)
    return total


class Intro:
    def __init__(self, size: tuple[int, int], cols: int, rows: int):
        rng = np.random.default_rng(5)
        self.size = size
        self.x, self.y = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows)
        sun_x = 0.5 + math.tan(SUN_AZIMUTH) * CAMERA_DISTANCE / VIEW_WIDTH
        sun_y = HORIZON - SUN_HEIGHT * CAMERA_DISTANCE / VIEW_WIDTH * size[0] / size[1]
        spread = np.hypot((self.x - sun_x) * 0.8, self.y - sun_y)
        patches = np.sin(5.0 * self.x + 3.0 * self.y + 1.0) * np.sin(7.0 * self.y - 3.0 * self.x)
        order = spread / spread.max() + 0.10 * patches + rng.uniform(-0.035, 0.035, spread.shape)
        order = (order - order.min()) / np.ptp(order)
        self.begin = -0.14 + order * (1.12 - REVEAL_SOFTNESS)

        self.mote = rng.uniform(0, 1, (MOTE_COUNT, 6))
        radius = max(3, round(MOTE_SIZE * size[0] / WIDTH))
        d = np.abs(np.arange(-radius, radius + 1)) / radius
        ring = np.hypot(d[:, None], d[None])
        glow = np.exp(-(ring / 0.16) ** 2) + 0.28 * np.exp(-(ring / 0.45) ** 2) * np.clip(1 - ring, 0, 1)
        self.sprites = []
        for step in range(1, 25):
            image = np.clip(glow, 0, 1)[:, :, None] * np.array(MOTE_COLOR) * MOTE_LIGHT * step / 24
            self.sprites.append(pygame.surfarray.make_surface(image.astype(np.uint8)))

    def soften(self, color: np.ndarray, material: np.ndarray, t: float) -> None:
        reveal = smoothstep(self.begin, self.begin + REVEAL_SOFTNESS, t)
        flow = 2.2 * t
        fog = (0.55 + 0.25 * np.sin(4.0 * self.x + 9.0 * self.y - flow)
               + 0.20 * np.sin(7.0 * self.x - 15.0 * self.y + 1.6 * flow))
        low = np.exp(-((self.y - HORIZON - 0.02) / 0.17) ** 2)
        rise = float(smoothstep(-0.05, 0.22, t))
        veil = MIST_DENSITY * rise * (1.0 - reveal ** 1.6) * fog * low
        color[:] = color * reveal[..., None] + np.array(MIST_COLOR) * veil[..., None]
        material[reveal < 0.22] = SKY_M

    def draw_motes(self, canvas: pygame.Surface, seconds: float) -> None:
        for x, y, start, life, phase, drift in self.mote:
            age = (seconds - start * INTRO_SECONDS) / (2.4 + 2.2 * life)
            if not 0.0 < age < 1.0:
                continue
            sprite = self.sprites[int(23.99 * math.sin(math.pi * age) ** 2)]
            px = (x + 0.030 * math.sin(TAU * phase + 1.1 * seconds) + 0.05 * (drift - 0.3) * age) * self.size[0]
            py = (0.34 + 0.52 * y - 0.045 * age) * self.size[1]
            canvas.blit(sprite, (round(px) - sprite.get_width() // 2, round(py) - sprite.get_height() // 2),
                        special_flags=pygame.BLEND_RGB_ADD)


class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        self.cx, self.horizon = width / 2, HORIZON * height
        spacing = max(0.034, 0.80 * cell_w / self.focal * CAMERA_DISTANCE)

        rng = np.random.default_rng(SEED)
        points = Points()
        limb = build_tree(points, rng, np.random.default_rng(SEED + 1), spacing)
        build_shore(points, rng)
        self.pos, self.color, self.material, self.anchor, self.flex, self.phase = points.build()
        self.swing = build_swing(limb, spacing)
        self.leaf_seed = rng.uniform(0, 1, (FALLING_LEAVES, 6))
        self.leaf_color = ramp3(LEAF_MID, LEAF_LIGHT, (240, 214, 110),
                                rng.uniform(0.2, 1, FALLING_LEAVES))
        self.all_color = np.concatenate([self.color, self.swing[4], self.leaf_color])
        self.all_material = np.concatenate(
            [self.material, self.swing[5], np.full(FALLING_LEAVES, LEAF_M, np.int8)])

        self.u = ((np.arange(self.cols) + 0.5) * cell_w - self.cx) / self.focal
        self.u = self.u.astype(np.float32)
        self.v = (self.horizon - (np.arange(self.rows) + 0.5) * cell_h) / self.focal
        self.v = self.v.astype(np.float32)
        self.first_water = int(np.argmax(self.v < -1e-4))
        rows = (np.arange(self.rows) + 0.5) / self.rows
        self.twinkle = rng.uniform(0, TAU, (self.rows - self.first_water, self.cols))
        self.fade = (smoothstep(1.0, 0.865, rows) * (0.45 + 0.55 * smoothstep(0.0, 0.16, rows)))

        self.intro = Intro((width, height), self.cols, self.rows)

    def animate(self, phase: float) -> tuple[np.ndarray, float]:
        pos = self.pos + branch_sway(self.anchor, phase)
        wave = phase + 0.55 * self.anchor[:, 0] + 0.3 * self.anchor[:, 2] - self.phase
        gust = (0.5 + np.sin(wave) + 0.45 * np.sin(2 * wave + 1.3)
                + 0.22 * np.sin(5 * phase + 2.1 * self.anchor[:, 0] - 2 * self.phase))
        pos[:, 0] += WIND * self.flex * gust
        pos[:, 2] += WIND * 0.4 * self.flex * np.sin(wave + 1.0)

        pivot, axis, push, local, _, _ = self.swing
        angle = math.radians(SWING_ANGLE) * math.sin(SWING_CYCLES * phase)
        c, s = math.cos(angle), math.sin(angle)
        y, d = local[:, 1] * c + local[:, 2] * s, local[:, 2] * c - local[:, 1] * s
        origin = pivot + branch_sway(pivot[None], phase)[0]
        swing = origin + local[:, :1] * axis + d[:, None] * push + y[:, None] * np.array([0, 1.0, 0])

        r = self.leaf_seed
        fall = (phase / TAU + r[:, 0]) % 1.0
        leaves = np.stack([-2.6 + 5.4 * r[:, 1] + 0.9 * WIND * fall + 0.22 * np.sin(TAU * (2 * fall + r[:, 2])),
                           (3.2 + 2.0 * r[:, 3]) * (1 - fall),
                           -0.5 + 2.6 * r[:, 4] + 0.15 * np.cos(TAU * (2 * fall + r[:, 5]))], axis=1)
        return np.concatenate([pos, swing, leaves]).astype(np.float32), math.degrees(angle)


    def zbuffer(self, col, row, depth, first: int = 0) -> np.ndarray:
        ok = np.flatnonzero((col >= 0) & (col < self.cols) & (row >= first) & (row < self.rows))
        cell, d = row[ok] * self.cols + col[ok], depth[ok]
        near = np.full(self.rows * self.cols, np.inf, np.float32)
        np.minimum.at(near, cell, d)
        winner = np.full(self.rows * self.cols, -1, np.int64)
        hit = d == near[cell]
        winner[cell[hit]] = ok[hit]
        return winner.reshape(self.rows, self.cols)

    def render(self, phase: float, intro_time: float = 1.0):
        yaw = math.radians(CAMERA_SWAY) * math.sin(phase)
        ca, sa = math.cos(yaw), math.sin(yaw)
        pos, swing_angle = self.animate(phase)
        x, y, z = pos.T
        depth = CAMERA_DISTANCE - (x * sa + z * ca)
        zoom = self.focal / depth
        screen_x = self.cx + zoom * (x * ca - z * sa)
        screen_y = self.horizon - zoom * (y - CAMERA_HEIGHT)
        col = np.floor(screen_x / self.cell_w).astype(np.int64)
        row = np.floor(screen_y / self.cell_h).astype(np.int64)
        mirror_row = np.floor((self.horizon + zoom * (y + CAMERA_HEIGHT)) / self.cell_h).astype(np.int64)
        front = self.zbuffer(col, row, depth)
        mirror = self.zbuffer(col, mirror_row, depth)

        sun_u = math.tan(SUN_AZIMUTH + yaw)
        color = np.zeros((self.rows, self.cols, 3), np.float32)
        material = np.zeros((self.rows, self.cols), np.int64)
        w = self.first_water
        uu, vv = np.meshgrid(self.u, self.v[:w])
        color[:w], material[:w] = sky_color(uu, vv, sun_u)
        self._lake(color[w:], material[w:], mirror, sun_u, ca, sa, phase)

        solid = front >= 0
        color[solid] = self.all_color[front[solid]]
        material[solid] = self.all_material[front[solid]]
        color *= self.fade[:, None, None] * BRIGHTNESS
        if intro_time < 1.0:
            self.intro.soften(color, material, intro_time)
        leaves = int((material == LEAF_M).sum())
        return np.clip(color, 0, 255), material, swing_angle, leaves

    def _lake(self, color, material, mirror, sun_u, ca, sa, phase) -> None:
        w = self.first_water
        uu, vv = np.meshgrid(self.u, self.v[w:])

        def world(t):
            xc, zc = uu * t, CAMERA_DISTANCE - t
            return xc * ca + zc * sa, zc * ca - xc * sa

        t = (CAMERA_HEIGHT - 0.55) / -vv
        for _ in range(7):
            t = (CAMERA_HEIGHT - np.maximum(land_height(*world(t)), 0.0)) / -vv
        x, z = world(t)
        h = land_height(x, z)
        row_depth = t * t * self.cell_h / (self.focal * CAMERA_HEIGHT)
        slope = RIPPLE * wave_slope(x, z, row_depth, phase)

        near = np.clip(9.0 / t, 0.15, 1.6)
        rr, cc = np.indices(uu.shape)
        r = np.clip(rr + w + np.rint(0.9 * slope * near).astype(int), w, self.rows - 1)
        c = np.clip(cc + np.rint(0.75 * slope * near).astype(int), 0, self.cols - 1)
        image = mirror[r, c]
        sky, _ = sky_color(uu, np.maximum(-vv + 0.018 * slope * near, 0.001), sun_u)
        has = image >= 0
        sky[has] = self.all_color[image[has]] * 0.72
        fresnel = np.clip(0.60 - 1.05 * -vv, 0.28, 0.60)
        body = mix(rgb(WATER_DEEP), rgb(WATER_LIGHT), np.clip(0.42 + 0.26 * slope, 0, 1))
        water = mix(body, sky, fresnel)

        path = np.exp(-((uu - sun_u) / (0.016 + 0.10 * -vv)) ** 2)
        sparkle = path * smoothstep(0.1, 1.5, slope + 0.9 * np.sin(self.twinkle + 5 * phase)) * ~has
        water = mix(water, rgb(SUN_COLOR), 0.85 * sparkle)
        water *= (0.55 + 0.45 * smoothstep(0.0, -0.16, h))[..., None]

        grain = np.sin(9 * x + 4 * z) * np.sin(7 * z - 5 * x + 1.0)
        shade = 0.30 + 0.16 * grain + 0.10 * z - 0.20 * np.exp(-((x + 1.6) ** 2 + z ** 2) / 1.2)
        land = mix(rgb(GRASS_DARK), rgb(GRASS_LIGHT), np.clip(shade, 0, 1))
        land = mix(rgb(MUD_COLOR) * (0.8 + 0.2 * grain)[..., None], land, smoothstep(0.02, 0.12, h))
        is_land = h > 0.0
        color[:] = np.where(is_land[..., None], land, water)
        material[:] = np.where(is_land, LAND_M, np.where(sparkle > 0.35, GLINT_M, WATER_M))


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    return pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=bold), size)


class Painter:
    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(8, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        self.grid_size = (self.scene.cols * self.cell_w, self.scene.rows * self.cell_h)
        self.mask = pygame.Surface(self.grid_size, 0, 32)
        self._build_atlas(font)

    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(t for group in TOKENS for t in group)))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        for i, ch in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(ch, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            ink = pygame.surfarray.array3d(cell)[:, :, 0] / 255.0
            gray = np.rint(255 * (CELL_FILL + (1 - CELL_FILL) * ink)).astype(np.uint32)
            self.atlas[i] = gray * 0x010101
        flat = [t for group in TOKENS for t in group]
        self.token_len = np.array([len(t) for t in flat])
        self.tokens = np.zeros((len(flat), max(self.token_len)), np.int64)
        for i, text in enumerate(flat):
            self.tokens[i, :len(text)] = [chars.index(c) for c in text]

    def draw(self, seconds: float) -> pygame.Surface:
        phase = TAU * ((seconds - INTRO_SECONDS) / LOOP_SECONDS % 1.0)
        intro_time = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, swing_angle, leaves = self.scene.render(phase, intro_time)
        rows, cols = np.indices(material.shape)
        light = color @ np.array([0.30, 0.59, 0.11])
        token = material * 3 + (light > 52).astype(int) + (light > 118)
        char = self.tokens[token, (cols + 5 * rows) % self.token_len[token]]
        char[light < 6] = self.blank

        pixels = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid_size)
        pygame.surfarray.blit_array(self.mask, pixels)
        tint = pygame.surfarray.make_surface(color.astype(np.uint8).transpose(1, 0, 2))
        tint = pygame.transform.scale(tint, self.grid_size).convert(self.mask)
        self.mask.blit(tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.fill(BACKGROUND)
        self.canvas.blit(self.mask, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        if INTRO_SECONDS > 0:
            self.scene.intro.draw_motes(self.canvas, seconds)
        self._draw_hud(swing_angle, leaves, int((char != self.blank).sum()))
        return self.canvas

    def _draw_hud(self, swing_angle: float, leaves: int, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"swing {swing_angle:+06.2f}°   leaves {leaves:,}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "14", "-preset", "medium", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + LOOP_SECONDS) * FPS)
        self.index = 0
        script = Path(__file__).resolve()
        suffix = "" if mode == "social" else f"_{mode}"
        folder = script.parents[1] / VIDEO_FOLDER
        folder.mkdir(exist_ok=True)
        self.path = folder / f"{script.stem}{suffix}.mp4"
        self.temp = self.path.with_suffix(".part.mp4")
        self.writer = imageio.get_writer(str(self.temp), fps=FPS, codec=codec, quality=None,
                                         pixelformat=pixfmt, macro_block_size=2,
                                         ffmpeg_params=params)

    def step(self, painter: Painter) -> bool:
        canvas = painter.draw(self.index / FPS)
        self.writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
        self.index += 1
        if self.index < self.total:
            return False
        self.writer.close()
        self.temp.replace(self.path)
        return True

    def cancel(self) -> None:
        self.writer.close()
        self.temp.unlink(missing_ok=True)


def start_export(mode: str) -> Exporter | None:
    try:
        return Exporter(mode)
    except ImportError:
        print('Video kaydı için: py -m pip install "imageio[ffmpeg]"')
    except (OSError, RuntimeError) as err:
        print(f"Kayıt başlatılamadı: {err}")
    return None


def open_window(width: int, height: int) -> pygame.Surface:
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / width, desk_h * 0.88 / height)
    return pygame.display.set_mode((round(width * fit), round(height * fit)), pygame.RESIZABLE)


def fit_size(window: pygame.Surface, width: int, height: int) -> tuple[int, int]:
    w, h = window.get_size()
    fit = min(w / width, h / height)
    return max(160, round(width * fit)), max(284, round(height * fit))


def present(window: pygame.Surface, canvas: pygame.Surface, size: tuple[int, int]) -> None:
    if canvas.get_size() != size:
        canvas = pygame.transform.smoothscale(canvas, size)
    w, h = window.get_size()
    window.fill(BACKGROUND)
    window.blit(canvas, ((w - size[0]) // 2, (h - size[1]) // 2))
    pygame.display.flip()


def run_interactive(width: int, height: int) -> None:
    window = open_window(width, height)
    title = Path(__file__).name
    pygame.display.set_caption(title)
    painter = Painter(*fit_size(window, width, height))
    export_painter: Painter | None = None
    clock = pygame.time.Clock()
    seconds, paused = 0.0, False
    exporter: Exporter | None = None
    clock.tick()

    while True:
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or (escape and exporter is None):
                if exporter:
                    exporter.cancel()
                return
            if event.type != pygame.KEYDOWN:
                continue
            if escape:
                exporter.cancel()
                exporter = None
                pygame.display.set_caption(f"{title} - kayıt iptal edildi")
            elif exporter is None:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    seconds = 0.0
                elif event.key == pygame.K_s:
                    exporter = start_export("social" if event.mod & pygame.KMOD_SHIFT else "lossless")
                    if exporter is None:
                        pygame.display.set_caption(f"{title} - kayıt başlatılamadı (terminale bakın)")

        size = fit_size(window, width, height)
        if exporter:
            export_painter = export_painter or Painter(width, height)
            done = exporter.step(export_painter)
            pygame.display.set_caption(f"{title} - kayıt {exporter.index}/{exporter.total}")
            if done:
                print(f"Kaydedildi: {exporter.path}")
                pygame.display.set_caption(f"{title} - kaydedildi: {exporter.path.name}")
                exporter = None
            present(window, export_painter.canvas, size)
            clock.tick()
            continue

        dt = min(clock.tick(FPS) / 1000.0, 0.1)
        if not paused:
            seconds += dt
        if painter.size != size:
            painter = Painter(*size)
        present(window, painter.draw(seconds), size)


def run_export(width: int, height: int, mode: str) -> None:
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    try:
        painter = Painter(width, height)
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Göl kıyısında salıncaklı salkım söğüt")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (2 = 4K)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam döngüyü kaydet ve çık")
    args = parser.parse_args()
    if not 0.2 <= args.scale <= 4.0:
        parser.error("--scale 0.2 ile 4 arasında olmalı")
    width, height = (2 * round(v * args.scale / 2) for v in (WIDTH, HEIGHT))

    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.init()
    try:
        if args.export:
            run_export(width, height, args.export)
        else:
            run_interactive(width, height)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
