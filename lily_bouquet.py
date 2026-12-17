from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
LOOP_SECONDS = 11.0
START_ANGLE = 30.0
BACKGROUND = (5, 5, 5)
SEED = 4

INTRO_SECONDS = 4.0
INTRO_FLIGHT = 0.22
INTRO_DOTS = 40000
INTRO_DOT_SIZE = 2.6
INTRO_TURNS = 1.3
INTRO_GLOW = 0.14
BLOOM_START, BLOOM_END = 0.52, 1.0

LILY_RINGS = ((3, 27.0, 30.0), (6, 70.0, 0.0))
LILY_LENGTH = 1.22
PETAL_WIDTH = 0.33
SEPAL_WIDTH = 0.22
DEW_PER_PETAL = 4
ROSE_SIZE = 0.43
ROSE_CREAM_RATIO = 0.40
LEAF_COUNT = 26
BREATH = 0.05

BUTTERFLY = True
BUTTERFLY_SPAN = 1.35
BUTTERFLY_FLAPS = 30

CLOSEUP_LILY = 1
CLOSEUP_ZOOM = 2.3
CLOSEUP_TIMES = (0.16, 0.42, 0.62, 0.88)
CLOSEUP_SLOWDOWN = 0.62

CAMERA_TILT = 30.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 6.7
CENTER_HEIGHT = 1.05

CHAR_SIZE = 10
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.22
OUTLINE = 0.55
PREVIEW_DETAIL = 0.45

LILY_WHITE, LILY_PINK, LILY_DEEP = (255, 242, 248), (250, 98, 168), (214, 14, 100)
LILY_SPOT, LILY_THROAT = (122, 0, 44), (190, 216, 84)
PETAL_SHADOW = (236, 128, 184)
FILAMENT_COLOR, ANTHER_COLOR, STIGMA_COLOR = (224, 226, 172), (164, 60, 16), (150, 70, 110)
ROSE_PINK, ROSE_PINK_DARK = (244, 150, 150), (128, 34, 52)
ROSE_CREAM, ROSE_CREAM_DARK = (250, 230, 188), (146, 98, 56)
LEAF_LIGHT, LEAF_DARK = (104, 158, 74), (16, 46, 26)
PAPER_LIGHT, PAPER_DARK = (246, 164, 184), (150, 62, 92)
RIBBON_LIGHT, RIBBON_DARK = (255, 236, 226), (176, 120, 124)
MORPHO_LIGHT, MORPHO_BLUE, MORPHO_EDGE = (120, 222, 255), (26, 120, 246), (22, 34, 84)
DUST_COLOR = (150, 226, 255)

USERNAME = "halilcolak.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


EMPTY_M, LILY_M, STAMEN_M, ROSE_M, LEAF_M, PAPER_M, RIBBON_M, WING_M, DEW_M = range(9)
TOKENS = (
    (" ", " ", " "),
    ("~;", "lily()", "bloom{}lily()"),
    ("i;", "ij", "01"),
    ("(;)", "rose()", "rose(){}"),
    (";,", "leaf;", "leaf()"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("\\/", "fly()", "morpho{}"),
    ("o", "o", "@"),
)

TAU = math.tau
WORKERS = min(5, os.cpu_count() or 1)
POINTS_PER_WORKER = 30000
PAPER_GRAIN = 1.5
GOLDEN = math.pi * (3.0 - math.sqrt(5.0))
DOME_CENTER = np.array([0.0, -0.45, 0.0])
KEY_LIGHT = np.array([-0.50, 0.68, 0.54]) / np.linalg.norm([-0.50, 0.68, 0.54])
RIM_LIGHT = np.array([0.80, 0.35, 0.10]) / np.linalg.norm([0.80, 0.35, 0.10])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def direction(polar: float, azimuth: float) -> np.ndarray:
    return np.array([math.sin(polar) * math.sin(azimuth), math.cos(polar), math.sin(polar) * math.cos(azimuth)])


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def spread_order(rows: int, cols: int) -> np.ndarray:
    return (np.arange(rows)[:, None] * 0.7548776662 + np.arange(cols)[None] * 0.5698402910) % 1.0


class Points:
    def __init__(self):
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.done: list[tuple[np.ndarray, ...]] = []
        self.chunks: list[tuple] = []
        self.raw: list[np.ndarray] = []
        self.total = 0

    def add(self, pos, nrm, color, material, order=None):
        pos = np.asarray(pos, np.float32)
        if order is None:
            order = spread_order(*pos.shape[:2]) if pos.ndim == 3 else np.arange(len(pos)) * 0.6180339887 % 1.0
        pos = pos.reshape(-1, 3)
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        color = np.broadcast_to(np.asarray(color, np.float32).reshape(-1, 3), pos.shape)
        self.parts.append((pos, nrm, color, np.full(len(pos), material, np.int8), order.ravel()))

    def close(self, axis=(0.0, 0.0, 0.0), hidden: float = -1.0) -> None:
        self.raw = [part[0] for part in self.parts]
        pos, nrm, color, material, order = (np.concatenate(c) for c in zip(*self.parts))
        self.parts = []
        rank = np.argsort(order, kind="stable")
        center = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
        radius = float(np.linalg.norm(pos - center, axis=1).max())
        self.done.append((pos[rank], nrm[rank], color[rank], material[rank]))
        self.chunks.append((self.total, len(pos), center, radius, axis, hidden))
        self.total += len(pos)

    def build(self):
        return (*(np.concatenate(c) for c in zip(*self.done)), self.chunks)


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def arrange() -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(SEED)
    lilies = []
    for count, polar, turn in LILY_RINGS:
        for k in range(count):
            lilies.append(direction(math.radians(polar + rng.uniform(-3, 3)),
                                    TAU * k / count + math.radians(turn + rng.uniform(-4, 4))))
    spots = normalize(rng.normal(0, 1, (9000, 3)))
    spots = spots[spots[:, 1] > math.cos(math.radians(93.0))]
    clear = (spots @ np.array(lilies).T).max(axis=1) < math.cos(0.30)
    roses: list[np.ndarray] = []
    for spot in spots[clear]:
        if all(spot @ other < math.cos(0.42) for other in roses):
            roses.append(spot)
    return lilies, roses


def visible_from_outside(pos: np.ndarray, size: float) -> np.ndarray:
    seen = np.zeros(len(pos), bool)
    views = [(0.0, 0.0)] + [(polar, TAU * k / 10) for polar in (0.45, 0.90, 1.35) for k in range(10)]
    for polar, azimuth in views:
        axis = direction(polar, azimuth)
        frame = flower_frame(axis, 0.0)
        x, depth, y = (pos @ frame.T).T
        col = np.floor((x - x.min()) / size).astype(np.int64)
        row = np.floor((y - y.min()) / size).astype(np.int64)
        cell = row * (col.max() + 1) + col
        top = np.full(cell.max() + 1, -np.inf)
        np.maximum.at(top, cell, depth)
        seen |= depth >= top[cell] - 0.04
    return seen


def build_rose(points: Points, axis, light, dark, spin, spacing, lily_dirs, kept: list[np.ndarray]) -> None:
    frame = flower_frame(axis, spin)
    origin = DOME_CENTER + axis * 1.60
    petals = 17
    for k in range(petals):
        q = k / (petals - 1)
        reach = ROSE_SIZE * (0.95 + 0.22 * q)
        span = 1.35 - 0.50 * q
        ns = max(6, int(0.75 * reach / spacing))
        nu = max(6, int(2 * span * ROSE_SIZE * (0.25 + 0.75 * q) / spacing))
        s = np.linspace(0.25, 1.0, ns)[:, None]
        u = np.linspace(-1, 1, nu)[None]
        lean = math.radians(3 + 62 * q ** 1.15)
        curl = 0.55 * q * smoothstep(0.62, 1.0, s)
        edge = 1.0 - 0.20 * np.abs(u) ** 2.6
        radius = 0.035 + 0.11 * q + reach * s * edge * math.sin(lean) * 0.80 + 0.11 * curl
        radius = radius + 0.03 * u * (1 - 0.4 * q)
        height = reach * s * edge * math.cos(lean) * (1.0 - 0.12 * q) - 0.09 * curl + 0.06 * (1 - q)
        angle = GOLDEN * k + u * span
        local = np.stack([radius * np.cos(angle), height, radius * np.sin(angle)], axis=-1)
        pos = origin + local @ frame
        tone = smoothstep(0.62, 1.0, s) * (0.85 + 0.15 * q) + 0.08 * math.sin(k * 2.1)
        color = mix(rgb(dark), rgb(light), np.clip(tone, 0, 1))
        cover = (normalize(pos - DOME_CENTER) @ lily_dirs.T).max(axis=-1)
        color = color * (1.0 - 0.28 * smoothstep(math.cos(0.50), math.cos(0.18), cover))[..., None]
        color = color * (1.0 - 0.45 * smoothstep(0.70, 1.22, radius / ROSE_SIZE))[..., None]
        keep = kept[k].reshape(pos.shape[:2]) if kept else np.ones(pos.shape[:2], bool)
        points.add(pos[keep], sheet_normals(pos)[keep], color[keep], ROSE_M, spread_order(*pos.shape[:2])[keep])
    points.close(axis, -0.60)


def rose_visibility(spacing: float) -> list[np.ndarray]:
    sample = Points()
    up = np.array([0.0, 1.0, 0.0])
    build_rose(sample, up, ROSE_PINK, ROSE_PINK_DARK, 0.0, spacing, up[None], [])
    seen = visible_from_outside(np.concatenate(sample.raw), spacing * 2.0)
    return np.split(seen, np.cumsum([len(part) for part in sample.raw])[:-1])


def build_leaves(points: Points, rng, spacing: float, rose_dirs: np.ndarray, lily_dirs: np.ndarray) -> None:
    count = int(TAU * 2 * 1.56 ** 2 / (1.3 * spacing) ** 2)
    index = np.arange(count)
    height = 1.0 - 2.0 * (index + 0.5) / count
    turn, ring = GOLDEN * index, np.sqrt(1.0 - height ** 2)
    d = np.stack([ring * np.sin(turn), height, ring * np.cos(turn)], axis=1)
    d, turn = d[height > -0.37], np.arctan2(d[:, 0], d[:, 2])[height > -0.37]
    polar = np.arccos(d[:, 1])
    tone = 0.28 + 0.22 * np.sin(9 * turn + 14 * polar) * np.sin(17 * polar - 4 * turn)
    color = mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone) * 0.6
    nearest = (d @ rose_dirs.T).argmax(axis=1)
    for k, axis in enumerate(rose_dirs):
        mine = (nearest == k) & (d @ axis < math.cos(0.20))
        points.add(DOME_CENTER + d[mine] * 1.56, d[mine], color[mine], LEAF_M)
        points.close(axis, -0.45)
    for k in range(LEAF_COUNT):
        azimuth = TAU * (k + rng.uniform(-0.3, 0.3)) / LEAF_COUNT
        axis = direction(math.radians(rng.uniform(58, 86)), azimuth)
        if (lily_dirs @ axis).max() > math.cos(0.36):
            continue
        side = normalize(np.cross(axis, [0.0, 1.0, 0.0]))
        side = normalize(side + rng.uniform(-0.5, 0.5) * np.cross(axis, side))
        back = np.cross(side, axis)
        length, width = rng.uniform(0.95, 1.25), rng.uniform(0.13, 0.19)
        s = np.linspace(0, 1, max(8, int(length / spacing)))[:, None]
        v = np.linspace(-1, 1, max(5, int(2 * width / spacing)))[None]
        w = width * np.sin(math.pi * s ** 0.8) ** 0.8
        grid = (DOME_CENTER + axis * (1.45 + length * s)[..., None] + side * (w * v)[..., None]
                + back * (0.22 * s ** 2 + 0.05 * np.abs(v))[..., None])
        tone = np.clip(0.35 + 0.45 * s - 0.35 * np.exp(-(v / 0.22) ** 2) + rng.uniform(-0.1, 0.1), 0, 1)
        points.add(grid, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)
        points.close()


def build_paper(points: Points, spacing: float) -> None:
    stops = (0.0, 0.10, 0.16, 0.50, 0.78, 1.0, 1.2)
    radii = (0.95, 0.42, 0.36, 1.34, 2.16, 2.76, 3.18)
    heights = (-5.15, -4.42, -4.10, -2.10, -0.80, 0.02, 0.52)
    for layer, (corners, turn, gap) in enumerate(((5, 0.2, 0.0), (6, 0.75, 0.09))):
        a = np.linspace(0, TAU, int(TAU * 2.5 / spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(6.4 / spacing))[:, None]
        wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
        q = s * (0.84 + (0.25 - 0.05 * layer) * wedge ** 1.2)
        fold = np.sin(a * corners * 3 + 1.4 * layer) + 0.5 * np.sin(a * corners * 5 + 2.0)
        r = np.interp(q, stops, radii) + gap * smoothstep(0.2, 0.8, q)
        r = r * (1 + 0.040 * fold * smoothstep(0.02, 0.35, q) * (1 - 0.45 * q) + 0.05 * fold * smoothstep(0.12, 0.0, q))
        y = np.interp(q, stops, heights) - 0.10 * layer * smoothstep(0.3, 0.9, q)
        grid = np.stack([r * np.sin(a), y, r * np.cos(a)], axis=-1)
        tone = 0.62 + 0.10 * fold + 0.22 * smoothstep(0.35, 1.0, s) - 0.45 * np.exp(-((q - 0.14) / 0.06) ** 2)
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
        color = mix(color, rgb((255, 226, 232)), 0.75 * smoothstep(0.975, 0.99, s))
        nrm = sheet_normals(grid)
        order = spread_order(*grid.shape[:2])
        keep = (order * 7.0) % 1.0 < 1.15 * r / 2.9
        for rows in np.array_split(np.arange(grid.shape[0]), 14):
            for cols in np.array_split(np.arange(grid.shape[1]), 24):
                part = np.ix_(rows, cols)
                mask = keep[part]
                points.add(grid[part][mask], nrm[part][mask], color[part][mask], PAPER_M, order[part][mask])
                middle = a[0, cols].mean()
                inner = q[part].mean() < 0.70
                points.close((math.sin(middle), 0.0, math.cos(middle)) if inner else (0.0, 0.0, 0.0), -0.15)


def build_ribbon(points: Points, spacing: float) -> None:
    a = np.linspace(0, TAU, int(TAU * 0.5 / spacing), endpoint=False)[None]
    h = np.linspace(-1, 1, max(6, int(0.34 / spacing)))[:, None]
    r = 0.44 + 0.03 * np.cos(h * 2.5)
    band = np.stack([r * np.sin(a), -4.22 + 0.17 * h * np.ones_like(a), r * np.cos(a)], axis=-1)
    tone = 0.80 + 0.2 * np.sin(h * 9) * np.ones_like(a)
    points.add(band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)

    front = np.array([0.0, -4.20, 0.52])
    for sign in (-1, 1):
        loop = bezier([(0, 0, 0), (sign * 0.85, 0.80, 0.16), (sign * 1.45, -0.25, 0.20), (0, 0, 0.10)], 60)
        tail = bezier([(0, 0, 0.05), (sign * 0.20, -0.35, 0.22), (sign * 0.28, -0.75, 0.20),
                       (sign * 0.62, -1.22, 0.30)], 40)
        for path, width, is_loop in ((loop, 0.17, True), (tail, 0.13, False)):
            n = int(path_length(path) / spacing)
            t = np.linspace(0, 1, n)
            center = resample(path, n)
            flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
            across = normalize(0.75 * flat + [0.0, 0.0, 0.66])
            v = np.linspace(-1, 1, max(6, int(2 * width / spacing)))
            pinch = smoothstep(1.0, 0.7, t) if is_loop else 1.0
            w = width * (0.35 + 0.65 * smoothstep(0, 0.3, t) * pinch)
            grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
            tone = np.clip(0.55 + 0.45 * np.abs(v)[None] + 0.2 * np.sin(5 * t)[:, None], 0, 1)
            points.add(grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
    ball = normalize(np.random.default_rng(1).normal(0, 1, (900, 3)))
    points.add(front + (0, 0, 0.08) + ball * (0.13, 0.15, 0.11), ball, rgb(RIBBON_LIGHT), RIBBON_M)
    points.close()


class Lilies:
    STEPS = 320

    def __init__(self, axes: list[np.ndarray], spacing: float):
        rng = np.random.default_rng(SEED + 2)
        self.count = len(axes)
        self.frames = np.stack([flower_frame(a, rng.uniform(0, TAU)) for a in axes]).astype(np.float32)
        self.origins = np.stack([DOME_CENTER + a * 1.80 for a in axes]).astype(np.float32)
        self.size = rng.uniform(0.95, 1.06, self.count).astype(np.float32)
        self.offset = rng.uniform(0, TAU, self.count)
        fields, self.chunks = [], []
        start = 0
        for lily, axis in enumerate(axes):
            parts = []
            for k in range(6):
                petal = self._petal(lily, k, rng, spacing)
                parts += [petal, self._dew(lily, k, rng, spacing)]
            joined = [np.concatenate(f) for f in zip(*parts)]
            rank = np.argsort(joined[-1], kind="stable")
            fields.append([f[rank] for f in joined[:-1]])
            self.chunks.append((start, len(rank), self.origins[lily] + axis * 0.45, 1.30, axis, -0.75))
            start += len(rank)
        (self.lily, self.row, self.step, phi, self.across, self.lift,
         self.tilt_v, self.tilt_s, color, material) = (np.concatenate(f) for f in zip(*fields))
        self.petals = start
        self.cos_phi, self.sin_phi = np.cos(phi), np.sin(phi)

        stamen_pos, stamen_nrm, stamen_color, stamen_material, _ = self._stamens(spacing * 1.35)
        self.stamen_pos, self.stamen_nrm = stamen_pos, stamen_nrm
        for lily, axis in enumerate(axes):
            self.chunks.append((start, len(stamen_pos), self.origins[lily] + axis * 0.45, 0.70, axis, -0.75))
            start += len(stamen_pos)
        self.color = np.concatenate([color, np.tile(stamen_color, (self.count, 1))]).astype(np.float32)
        self.material = np.concatenate([material, np.tile(stamen_material, self.count)])
        self.owner = np.concatenate([self.lily, np.repeat(np.arange(self.count), len(stamen_pos))])

    def _surface(self, s, v, width, wave_phase):
        shape = np.maximum(np.sin(math.pi * (0.07 + 0.93 * s) ** 0.95), 0.0) ** 0.80
        wave = 17 * s + wave_phase + 1.2 * np.sign(v)
        lift = (0.17 * v ** 2 - 0.055 * np.exp(-(v / 0.16) ** 2)) * shape * width / 0.29
        lift = lift + 0.050 * np.sin(wave) * np.abs(v) ** 2.5 * shape
        tilt_v = -(0.80 * v + 0.55 * np.sign(v) * np.exp(-((np.abs(v) - 0.12) / 0.14) ** 2)
                   + 0.10 * np.sin(v * 30.0) * (1 - v ** 2))
        tilt_s = -0.48 * np.cos(wave) * np.abs(v) ** 2.5
        return shape, lift, tilt_v, tilt_s

    def _petal_color(self, s, v):
        edge = 0.80 + 0.06 * np.sin(23 * s + 2.0 * np.sign(v)) - 0.22 * smoothstep(0.55, 1.0, s)
        blush = smoothstep(edge + 0.14, edge - 0.40, np.abs(v)) * (0.25 + 0.75 * smoothstep(1.04, 0.62, s))
        color = mix(rgb(LILY_WHITE), rgb(LILY_PINK), blush)
        heart = np.exp(-(v / (0.46 - 0.22 * s)) ** 2) * smoothstep(1.02, 0.50, s)
        color = mix(color, rgb(LILY_DEEP), 0.80 * heart)
        vein = 0.5 + 0.5 * np.cos(v * 30.0 * (1.0 - 0.15 * s))
        color = mix(color, rgb(LILY_DEEP), 0.20 * vein ** 3 * blush)
        rib = np.exp(-(v / 0.055) ** 2) * smoothstep(0.95, 0.60, s)
        color = mix(color, rgb(LILY_WHITE), 0.28 * rib)
        nectar = smoothstep(0.30, 0.12, s) * np.exp(-(v / 0.30) ** 2)
        color = mix(color, rgb(LILY_WHITE), 0.55 * smoothstep(0.26, 0.10, s))
        color = mix(color, rgb(LILY_THROAT), nectar)
        return color * (0.60 + 0.40 * smoothstep(0.0, 0.20, s))[..., None]

    def _petal(self, lily: int, k: int, rng, spacing: float):
        kind = k % 2
        width = SEPAL_WIDTH if kind else PETAL_WIDTH
        self.wave_phase = rng.uniform(0, TAU)
        ns, nv = int(LILY_LENGTH / spacing), max(7, int(2 * width / spacing))
        grids = np.meshgrid(np.linspace(0, 1, ns), np.linspace(-1, 1, nv), indexing="ij")
        order = spread_order(ns, nv).ravel()
        s, v = (g.ravel() for g in grids)
        shape, lift, tilt_v, tilt_s = self._surface(s, v, width, self.wave_phase)
        color = self._petal_color(s, v)
        freckles = 30 if kind else 46
        fs = 0.16 + 0.48 * rng.random(freckles) ** 0.9
        fv = rng.uniform(-0.70, 0.70, freckles)
        size = rng.uniform(0.010, 0.018, freckles)
        ds = (s[:, None] - fs) * LILY_LENGTH / 1.5
        dv = (v[:, None] - fv) * width
        bump = np.exp(-(ds ** 2 + dv ** 2) / size ** 2)
        strongest = bump.argmax(axis=1)
        rows = np.arange(len(s))
        peak = bump[rows, strongest]
        lift = lift + 0.014 * peak
        tilt_v = tilt_v + 0.9 * peak * dv[rows, strongest] / size[strongest]
        tilt_s = tilt_s + 0.9 * peak * ds[rows, strongest] / size[strongest]
        color = mix(color, rgb(LILY_SPOT), 0.92 * np.minimum(1.25 * peak, 1.0))
        return self._fields(lily, k, s, v * shape * width, lift, tilt_v, tilt_s, color, LILY_M, order)

    def _dew(self, lily: int, k: int, rng, spacing: float):
        width = SEPAL_WIDTH if k % 2 else PETAL_WIDTH
        at_s, at_v = rng.uniform(0.34, 0.90, DEW_PER_PETAL), rng.uniform(-0.75, 0.75, DEW_PER_PETAL)
        radius = rng.uniform(0.016, 0.034, DEW_PER_PETAL)
        n = max(5, int(2 * 0.034 / (spacing * 0.8)))
        a, b = (g.ravel() for g in np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij"))
        inside = np.hypot(a, b) <= 1.0
        a, b = a[inside], b[inside]
        drop = np.repeat(np.arange(DEW_PER_PETAL), len(a))
        a, b = np.tile(a, DEW_PER_PETAL), np.tile(b, DEW_PER_PETAL)
        s = np.clip(at_s[drop] + a * radius[drop] / LILY_LENGTH, 0, 1)
        shape, lift, _, _ = self._surface(at_s[drop], at_v[drop], width, self.wave_phase)
        dome = np.sqrt(np.maximum(1.0 - a ** 2 - b ** 2, 0.0))
        across = at_v[drop] * shape * width + b * radius[drop]
        color = mix(self._petal_color(at_s[drop], at_v[drop]), rgb((255, 250, 255)), 0.12 + 0.50 * smoothstep(0.2, 1.0, -a))
        color = color * (0.74 + 0.26 * dome)[:, None]
        order = np.linspace(0, 1, len(s), endpoint=False)
        return self._fields(lily, k, s, across, lift + 0.008 + 0.75 * radius[drop] * dome,
                            1.1 * b, 1.1 * a, color, DEW_M, order)

    def _fields(self, lily, k, s, across, lift, tilt_v, tilt_s, color, material, order):
        n = len(s)
        small = [f.astype(np.float32) for f in (np.full(n, TAU * k / 6), across, lift, tilt_v, tilt_s, color)]
        return (np.full(n, lily), np.full(n, lily * 2 + k % 2), np.rint(s * self.STEPS).astype(np.int64),
                *small, np.full(n, material, np.int8), order)

    def _stamens(self, spacing: float):
        points = Points()
        up = np.array([0.0, 1.0, 0.0])
        for k in range(7):
            angle = TAU * (k + 0.5) / 6
            is_pistil = k == 6
            out = np.array([math.cos(angle), 0, math.sin(angle)])
            reach = 0.90 if is_pistil else 0.72
            spread = 0.14 if is_pistil else 0.46
            path = bezier([up * 0.05, up * reach * 0.4 + out * 0.17 * spread,
                           up * reach * 0.8 + out * 0.38 * spread, up * reach + out * spread], 24)
            radius = (0.022, 0.018, 0.020) if is_pistil else (0.018, 0.013, 0.009)
            points.add(*tube(path, radius, spacing * 0.8), rgb(FILAMENT_COLOR), STAMEN_M)
            if is_pistil:
                ball = normalize(np.random.default_rng(2).normal(0, 1, (900, 3)))
                lobes = 1.0 + 0.22 * np.cos(3 * np.arctan2(ball[:, 2], ball[:, 0]))
                points.add(path[-1] + ball * (0.058, 0.035, 0.058) * lobes[:, None], ball, rgb(STIGMA_COLOR), STAMEN_M)
            else:
                along = np.linspace(-1, 1, 14)[:, None]
                tangent = np.cross(up, out)
                bar = path[-1] + 0.100 * along * tangent - 0.030 * along ** 2 * up
                points.add(*tube(bar, (0.016, 0.036, 0.040, 0.036, 0.016), spacing * 0.7), rgb(ANTHER_COLOR), STAMEN_M)
        points.close()
        return points.build()

    def curves(self, bloom: np.ndarray):
        s = np.linspace(0, 1, self.STEPS + 1)
        knots = np.array((0, 0.2, 0.4, 0.6, 0.8, 1.0))
        closed = np.interp(s, knots, (24, 14, 4, -4, -10, -15))
        opened = np.stack([np.interp(s, knots, (22, 38, 56, 76, 108, 158)),
                           np.interp(s, knots, (26, 43, 64, 88, 124, 176))])
        theta = np.radians(closed + (opened[None] - closed) * bloom[:, None, None]).reshape(-1, self.STEPS + 1)
        step = LILY_LENGTH / self.STEPS
        r = np.maximum(0.05 + np.cumsum(np.sin(theta), axis=1) * step, 0.01)
        h = np.cumsum(np.cos(theta), axis=1) * step
        return tuple(a.astype(np.float32) for a in (np.sin(theta), np.cos(theta), r, h, bloom))

    def petal_positions(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        sin, cos, r, h, bloom = curves
        lily, key = self.lily[ids], self.row[ids] * (self.STEPS + 1) + self.step[ids]
        lift = self.lift[ids]
        radial = r.ravel()[key] - lift * cos.ravel()[key]
        height = h.ravel()[key] + lift * sin.ravel()[key]
        across = self.across[ids] * (0.55 + 0.45 * bloom)[lily]
        c, s = self.cos_phi[ids], self.sin_phi[ids]
        local = np.stack([radial * c - across * s, height, radial * s + across * c], axis=1)
        return self._place(local * self.size[lily][:, None], lily, turn, True)

    def petal_normals(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        sin, cos, _, _, _ = curves
        key = self.row[ids] * (self.STEPS + 1) + self.step[ids]
        sn, cs, along, side = sin.ravel()[key], cos.ravel()[key], self.tilt_s[ids], self.tilt_v[ids]
        radial, height = along * sn - cs, sn + along * cs
        c, s = self.cos_phi[ids], self.sin_phi[ids]
        local = np.stack([radial * c - side * s, height, radial * s + side * c], axis=1)
        return normalize(self._place(local, self.lily[ids], turn, False))

    def stamen_positions(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        lily, point = np.divmod(ids, len(self.stamen_pos))
        grow = (0.35 + 0.65 * curves[4])[lily]
        local = self.stamen_pos[point] * np.stack([grow ** 2, grow, grow ** 2], axis=1)
        return self._place(local * self.size[lily][:, None], lily, turn, True)

    def stamen_normals(self, ids: np.ndarray, curves, turn: np.ndarray) -> np.ndarray:
        lily, point = np.divmod(ids, len(self.stamen_pos))
        return self._place(self.stamen_nrm[point], lily, turn, False)

    def _place(self, local: np.ndarray, lily: np.ndarray, turn: np.ndarray, moved: bool) -> np.ndarray:
        world = np.einsum("ij,ijk->ik", local, (self.frames @ turn)[lily])
        return world + (self.origins @ turn)[lily] if moved else world


class Butterfly:
    def __init__(self, spacing: float):
        half = BUTTERFLY_SPAN / 2
        g = np.arange(-1.1, 1.1, spacing * 0.75 / half)
        x, z = (a.ravel() for a in np.meshgrid(g[g > 0], g))
        r, a = np.hypot(x, z), np.degrees(np.arctan2(z, x))
        fore = np.interp(a, (-12, 2, 22, 42, 58, 72), (0.40, 0.74, 0.96, 1.08, 0.80, 0.0))
        hind = np.interp(a, (-84, -70, -48, -28, -8, 6), (0.0, 0.55, 0.80, 0.80, 0.66, 0.0))
        limit = np.maximum(fore, hind)
        ok = r < limit
        x, z, a, q = x[ok], z[ok], a[ok], r[ok] / limit[ok]
        color = mix(rgb(MORPHO_LIGHT), rgb(MORPHO_BLUE), smoothstep(0.10, 0.62, q))
        color = mix(color, rgb(MORPHO_EDGE), smoothstep(0.80, 0.88, q))
        color = mix(color, rgb((230, 240, 255)), smoothstep(0.90, 0.93, q) * (np.sin(a * 0.42) > 0.75))
        self.wing = np.stack([x, z], axis=1) * half
        parts = [tube(np.array([(0, 0, -0.52), (0, 0.02, 0), (0, 0.02, 0.46)]) * half,
                      np.array([0.02, 0.06, 0.07, 0.10, 0.07, 0.05]) * half, spacing * 0.6)]
        for sign in (-1, 1):
            parts.append(tube(np.array([(0, 0.03, 0.42), (sign * 0.12, 0.12, 0.62), (sign * 0.24, 0.16, 0.80)]) * half,
                              0.012, spacing * 0.6))
        self.body, self.body_n = (np.concatenate([p[i].reshape(-1, 3) for p in parts]) for i in (0, 1))
        body_color = np.tile(rgb((92, 70, 62)), (len(self.body), 1))
        self.color = np.concatenate([color, color, body_color]).astype(np.float32)
        self.material = np.full(len(self.color), WING_M, np.int8)

    @staticmethod
    def path(seconds: float) -> np.ndarray:
        phase = TAU * seconds / LOOP_SECONDS
        early = max(0.0, -seconds / INTRO_SECONDS) if INTRO_SECONDS > 0 else 0.0
        orbit = phase - TAU * INTRO_TURNS * early ** 1.6
        height = 2.15 + 0.28 * math.sin(2 * phase + 0.6) + 0.10 * math.sin(5 * phase)
        return np.array([2.30 * math.sin(orbit) - 5.0 * early ** 7, height - 6.6 * early ** 1.4,
                         (1.9 + 0.5 * early) * math.cos(orbit)])

    def pose(self, seconds: float) -> tuple[np.ndarray, np.ndarray]:
        phase = TAU * seconds / LOOP_SECONDS
        beat = math.sin(BUTTERFLY_FLAPS * phase)
        flap = math.radians(24 + 40 * beat)
        c, s = math.cos(flap), math.sin(flap)
        x, z = self.wing.T
        right = np.stack([x * c, x * s, z], axis=1)
        pos = np.concatenate([right, right * (-1, 1, 1), self.body])
        nrm = np.concatenate([np.tile([-s, c, 0.0], (len(x), 1)), np.tile([s, c, 0.0], (len(x), 1)), self.body_n])
        ahead = normalize((self.path(seconds + 0.04) - self.path(seconds - 0.04)) * (1.0, 0.6, 1.0))
        side = normalize(np.cross([-0.15, 1.0, 0.75], ahead))
        frame = np.stack([side, np.cross(ahead, side), ahead])
        where = self.path(seconds) + (0, -0.05 * beat, 0)
        return pos @ frame + where, nrm @ frame


class Intro:
    def __init__(self, size: tuple[int, int], arrive: np.ndarray, weight: np.ndarray, trail: np.ndarray, dots: int):
        rng = np.random.default_rng(5)
        self.size = size
        jitter = rng.uniform(-0.03, 0.03, len(arrive))
        self.arrive = INTRO_FLIGHT + np.clip(arrive + jitter, 0.0, 1.0) * (0.98 - INTRO_FLIGHT)
        dots = int(dots * min(1.0, 1.2 * size[0] / WIDTH))
        self.pick = np.argsort(rng.random(len(arrive)) / weight)[:dots]
        launch = self.arrive[self.pick] - INTRO_FLIGHT
        moments = np.linspace(0, 1, len(trail))
        self.start = np.stack([np.interp(launch, moments, trail[:, k]) for k in (0, 1)], axis=1)
        self.start += rng.normal(0, 0.022 * size[0], self.start.shape)
        self.drift = np.stack([rng.normal(0, 0.10, len(self.pick)), rng.uniform(0.02, 0.16, len(self.pick))], axis=1)
        self.drift *= size[0]

    def age(self, t: float) -> np.ndarray:
        return (t - self.arrive) * INTRO_SECONDS

    def flying(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p = 1.0 + (t - self.arrive[self.pick]) / INTRO_FLIGHT
        fly = np.flatnonzero((p > 0) & (p < 1))
        return fly, p[fly]

    def draw(self, canvas: pygame.Surface, fly: np.ndarray, progress: np.ndarray,
             target: np.ndarray, color: np.ndarray) -> None:
        p = progress[:, None]
        ease = smoothstep(0.0, 1.0, p)
        xy = self.start[fly] * (1 - ease) + target * ease + self.drift[fly] * np.sin(math.pi * p)
        x, y = np.rint(xy).astype(np.int64).T
        shade = mix(color, rgb(DUST_COLOR), 0.85 * (1.0 - p[:, 0]) ** 1.5)
        shade = np.clip(shade, 0, 255).astype(np.uint32)
        packed = (shade[:, 0] << 16) | (shade[:, 1] << 8) | shade[:, 2]
        dot = max(1, round(INTRO_DOT_SIZE * self.size[0] / WIDTH))
        ok = (x >= 0) & (y >= 0) & (x < self.size[0] - dot) & (y < self.size[1] - dot)
        x, y, packed = x[ok], y[ok], packed[ok]
        pixels = pygame.surfarray.pixels2d(canvas)
        for dx in range(dot):
            for dy in range(dot):
                pixels[x + dx, y + dy] = packed
        del pixels


class Scene:
    def __init__(self, width: int, height: int, cell_w: int, cell_h: int):
        self.cell_w, self.cell_h = cell_w, cell_h
        self.cols, self.rows = math.ceil(width / cell_w), math.ceil(height / cell_h)
        self.cx, self.cy = width / 2, height / 2
        self.focal = width * CAMERA_DISTANCE / VIEW_WIDTH
        coarse = 0.80 * cell_w / self.focal * CAMERA_DISTANCE
        spacing = coarse / CLOSEUP_ZOOM

        lily_dirs, rose_dirs = arrange()
        rng = np.random.default_rng(SEED + 1)
        points = Points()
        build_paper(points, spacing * PAPER_GRAIN)
        build_ribbon(points, coarse / 1.5)
        build_leaves(points, rng, spacing, np.array(rose_dirs), np.array(lily_dirs))
        kept = rose_visibility(spacing * 1.1)
        for axis in rose_dirs:
            cream = rng.random() < ROSE_CREAM_RATIO
            light, dark = (ROSE_CREAM, ROSE_CREAM_DARK) if cream else (ROSE_PINK, ROSE_PINK_DARK)
            build_rose(points, axis, light, dark, rng.uniform(0, TAU), spacing * 1.1, np.array(lily_dirs), kept)
        self.pos, self.nrm, color, material, chunks = points.build()
        self.lilies = Lilies(lily_dirs, spacing)
        self.butterfly = Butterfly(coarse / 2.0) if BUTTERFLY else None
        moving = [self.lilies] + ([self.butterfly] if BUTTERFLY else [])
        self.color = np.concatenate([color] + [m.color for m in moving])
        self.material = np.concatenate([material] + [m.material for m in moving])
        self.fixed = len(self.pos)
        self.petal_end = self.fixed + self.lilies.petals
        self.bouquet = self.fixed + len(self.lilies.color)
        chunks = chunks + [(self.fixed + c[0], *c[1:]) for c in self.lilies.chunks]
        self.chunk_start, self.chunk_count, centers, radii, axes, hidden = zip(*chunks)
        self.chunk_center, self.chunk_axis = (np.array(a, np.float32) for a in (centers, axes))
        self.chunk_radius, self.chunk_hidden = np.array(radii), np.array(hidden)
        self.chunk_paper = self.material[np.array(self.chunk_start)] == PAPER_M
        self.pool = ThreadPoolExecutor(WORKERS)
        self.detail = 1.0
        self.hero = self.lilies.origins[CLOSEUP_LILY] + self.lilies.frames[CLOSEUP_LILY, 1] * 0.45
        self.intro = Intro((width, height), *self._intro_plan(), self._trail(), INTRO_DOTS)

    def _trail(self) -> np.ndarray:
        tilt = math.radians(CAMERA_TILT)
        x, y, z = np.array([Butterfly.path((t - 1.0) * INTRO_SECONDS) for t in np.linspace(0, 1, 240)]).T
        zoom = self.focal / (CAMERA_DISTANCE - y * math.sin(tilt) - z * math.cos(tilt))
        lifted = y * math.cos(tilt) - z * math.sin(tilt) + CENTER_HEIGHT
        return np.stack([self.cx + zoom * x, self.cy - zoom * lifted], axis=1)

    def _intro_plan(self) -> tuple[np.ndarray, np.ndarray]:
        height = np.concatenate([self.pos[:, 1], self.lilies.origins[self.lilies.owner, 1]])
        climb = np.clip((height + 5.2) / 7.0, 0, 1)
        material = self.material[:self.bouquet]
        is_wrap = np.isin(material, (PAPER_M, RIBBON_M))
        is_lily = np.isin(material, (LILY_M, STAMEN_M, DEW_M))
        arrive = np.where(is_wrap, 0.70 * climb, np.where(is_lily, 0.02 + 0.80 * climb, 0.05 + 0.80 * climb))
        return arrive, np.where(is_lily, 2.0, 1.0)

    def bloom(self, phase: float, t: float) -> np.ndarray:
        order = np.linspace(0.30, 0, self.lilies.count)
        opened = smoothstep(0, 1, (t - BLOOM_START) / (BLOOM_END - BLOOM_START) * 1.30 - order)
        return opened * (1.0 - BREATH * (0.5 + 0.5 * np.sin(2 * phase + self.lilies.offset)))

    def adapt(self, elapsed: float) -> None:
        change = 0.90 if elapsed > 0.85 / FPS else 1.02
        self.detail = min(1.0, max(PREVIEW_DETAIL, self.detail * change))

    def closeness(self, phase: float, t: float) -> float:
        if t < 1:
            return 0.0
        begin, full, leave, end = CLOSEUP_TIMES
        u = phase / TAU
        return float(smoothstep(begin, full, u) * smoothstep(end, leave, u))

    def _select(self, turn: np.ndarray, zoom: float, pan: np.ndarray, forming: bool) -> np.ndarray:
        center = self.chunk_center @ turn
        scale = self.focal * zoom / (CAMERA_DISTANCE - center[:, 2])
        reach = self.chunk_radius * scale * 1.15
        seen = np.abs(scale * (center[:, 0] - pan[0])) < self.cx + reach
        seen &= np.abs(scale * (center[:, 1] - pan[1])) < self.cy + reach
        seen &= ((self.chunk_axis @ turn)[:, 2] > self.chunk_hidden) | (forming & self.chunk_paper)
        grain = np.where(self.chunk_paper, PAPER_GRAIN ** 2, 1.0)
        share = np.minimum(1.0, 0.85 * self.detail * grain * (zoom / CLOSEUP_ZOOM) ** 2)
        ranges = [np.arange(self.chunk_start[i], self.chunk_start[i] + math.ceil(self.chunk_count[i] * share[i]))
                  for i in np.flatnonzero(seen)]
        return np.concatenate(ranges)

    def _gather(self, ids: np.ndarray, fixed: np.ndarray, petals, stamens, fly: np.ndarray | None,
                curves, turn: np.ndarray) -> np.ndarray:
        a, b, c = np.searchsorted(ids, (self.fixed, self.petal_end, self.bouquet))
        parts = [fixed[ids[:a]] @ turn, petals(ids[a:b] - self.fixed, curves, turn),
                 stamens(ids[b:c] - self.petal_end, curves, turn)]
        if fly is not None:
            parts.append(fly[ids[c:] - self.bouquet])
        return np.concatenate(parts).astype(np.float32)

    def _spread(self, work, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        workers = min(WORKERS, len(arrays[0]) // POINTS_PER_WORKER)
        if workers < 2:
            return work(*arrays)
        parts = zip(*(np.array_split(a, workers) for a in arrays))
        return tuple(np.concatenate(c) for c in zip(*self.pool.map(lambda part: work(*part), parts)))

    def _project(self, pos: np.ndarray, zoom: float, pan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        depth = CAMERA_DISTANCE - pos[:, 2]
        scale = self.focal * zoom / depth
        return self.cx + scale * (pos[:, 0] - pan[0]), self.cy - scale * (pos[:, 1] - pan[1]), depth

    def render(self, phase: float, t: float):
        seconds = (t - 1.0) * INTRO_SECONDS if t < 1 else phase * LOOP_SECONDS / TAU
        yaw = phase + CLOSEUP_SLOWDOWN * math.sin(phase) + math.radians(START_ANGLE)
        tilt = math.radians(CAMERA_TILT)
        cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        view = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        turn = (view @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])).T.astype(np.float32)
        close = self.closeness(phase, t)
        zoom = CLOSEUP_ZOOM ** close
        shift = (1.0 - 1.0 / zoom) / (1.0 - 1.0 / CLOSEUP_ZOOM)
        hero = self.hero @ turn
        pan = np.array([0.0, -CENTER_HEIGHT]) * (1.0 - shift) + hero[:2] * shift
        bloom = self.bloom(phase, t)
        curves = self.lilies.curves(bloom)

        ids = self._select(turn, zoom, pan, t < 1)
        age = self.intro.age(t) if t < 1 else None
        if age is not None:
            ids = ids[age[ids] >= 0]
        fly_pos = fly_nrm = None
        if self.butterfly:
            fly_pos, fly_nrm = (a @ view.T for a in self.butterfly.pose(seconds))
            ids = np.concatenate([ids, np.arange(self.bouquet, len(self.color))])
        lilies = self.lilies

        def place(part: np.ndarray):
            pos = self._gather(part, self.pos, lilies.petal_positions, lilies.stamen_positions, fly_pos, curves, turn)
            screen_x, screen_y, depth = self._project(pos, zoom, pan)
            col = np.floor(screen_x / self.cell_w).astype(np.int64)
            row = np.floor(screen_y / self.cell_h).astype(np.int64)
            shown = np.flatnonzero((col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows))
            return part[shown], pos[shown], row[shown] * self.cols + col[shown], depth[shown]

        def light(part: np.ndarray, pos: np.ndarray):
            nrm = self._gather(part, self.nrm, lilies.petal_normals, lilies.stamen_normals, fly_nrm, curves, turn)
            return self._shade(part, pos, nrm)

        ids, pos, cell, d = self._spread(place, ids)
        total = self.rows * self.cols
        near = np.full(total, np.inf, np.float32)
        np.minimum.at(near, cell, d)
        front = d <= near[cell] + 0.040 / math.sqrt(zoom)
        ids, pos, cell, d = ids[front], pos[front], cell[front], d[front]
        shade, glint = self._spread(light, ids, pos)
        if age is not None:
            fresh = np.zeros(len(ids))
            part = ids < self.bouquet
            fresh[part] = np.exp(-age[ids[part]] / INTRO_GLOW)
            shade = mix(shade, rgb((255, 244, 248)), 0.7 * fresh)
        count = np.maximum(np.bincount(cell, minlength=total), 1)
        color = np.stack([np.bincount(cell, shade[:, k], minlength=total) / count for k in range(3)], axis=1)
        sparkle = np.zeros(total)
        np.maximum.at(sparkle, cell[glint > 0.2], glint[glint > 0.2])
        material = np.zeros(total, np.int64)
        first = d == near[cell]
        material[cell[first]] = self.material[ids[first]]
        material[sparkle > 0.45] = DEW_M
        shape = (self.rows, self.cols)
        color = color.reshape(*shape, 3) * self._contact(near.reshape(shape))[..., None] * BRIGHTNESS
        color = mix(color, rgb((255, 255, 255)), np.minimum(sparkle, 1.0).reshape(shape))
        material = material.reshape(shape)
        self._close_gaps(near.reshape(shape), color, material)
        height = (np.arange(self.rows) + 0.5) / self.rows
        color *= (1.0 - 0.92 * close * smoothstep(0.76, 0.93, height))[:, None, None]

        dots = None
        if age is not None:
            fly, progress = self.intro.flying(t)
            order = np.argsort(self.intro.pick[fly])
            fly, progress = fly[order], progress[order]
            pick = self.intro.pick[fly]
            target = self._gather(pick, self.pos, lilies.petal_positions, lilies.stamen_positions, None, curves, turn)
            tint = self.color[pick]
            peak = np.maximum(tint.max(axis=1, keepdims=True), 1.0)
            target = np.stack(self._project(target, zoom, pan)[:2], axis=1)
            dots = fly, progress, target, tint * np.maximum(1.0, 185.0 / peak)
        return np.clip(color, 0, 255), material, math.degrees(yaw), float(bloom.mean()), dots

    def _shade(self, ids: np.ndarray, pos: np.ndarray, nrm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE], np.float32) - pos)
        facing = np.einsum("ij,ij->i", nrm, view)
        nrm = nrm * np.where(facing < 0, -1.0, 1.0)[:, None]
        key = nrm @ KEY_LIGHT
        diffuse = np.maximum((key + 0.35) / 1.35, 0.0)
        rim = np.maximum(nrm @ RIM_LIGHT, 0.0) * (1.0 - np.abs(facing)) ** 2
        mirror = np.maximum(np.einsum("ij,ij->i", nrm, normalize(KEY_LIGHT + view)), 0.0)
        material = self.material[ids]
        shine = np.array([0, 0.13, 0.25, 0.04, 0.12, 0.10, 0.38, 0.30, 0.20])[material]
        ambient = np.array([0, 0.50, 0.54, 0.46, 0.38, 0.60, 0.58, 0.66, 0.62])[material]
        light = ambient + (1.10 - ambient) * diffuse + 0.30 * rim
        color = self.color[ids] * light[:, None]
        petal = (material == LILY_M) | (material == DEW_M)
        shadow = np.clip(1.05 - light[petal], 0.0, 0.5) * 2.0
        color[petal] *= 1.0 + shadow[:, None] * (rgb(PETAL_SHADOW) / 255.0 - 1.0)
        color += (255.0 * shine * mirror ** 24)[:, None]
        glint = np.where(material == DEW_M, smoothstep(0.90, 0.985, mirror), 0.0)
        return color, glint

    def _close_gaps(self, near: np.ndarray, color: np.ndarray, material: np.ndarray) -> None:
        near = np.where(np.isfinite(near), near, 99.0)
        for _ in range(2):
            for axis in (1, 0):
                before, after = np.roll(near, 1, axis), np.roll(near, -1, axis)
                gap = (near > np.maximum(before, after) + 0.09) & (np.abs(before - after) < 0.16)
                gap &= np.maximum(before, after) < 99.0
                rows, cols = np.nonzero(gap)
                dr, dc = (0, 1) if axis else (1, 0)
                after_row, after_col = (rows + dr) % self.rows, (cols + dc) % self.cols
                color[rows, cols] = 0.5 * (color[rows - dr, cols - dc] + color[after_row, after_col])
                material[rows, cols] = material[rows - dr, cols - dc]
                near[rows, cols] = np.maximum(before, after)[rows, cols]

    def _contact(self, near: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(near), near, 99.0)
        padded = np.pad(filled, 1, constant_values=99.0)
        closest = np.minimum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        return 1.0 - OUTLINE * smoothstep(0.10, 0.50, filled - closest)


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
        t = seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        color, material, angle, bloom, dots = self.scene.render(phase, t)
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
        if dots is not None:
            self.scene.intro.draw(self.canvas, *dots)
        self._draw_hud(angle, bloom, int((char != self.blank).sum()))
        return self.canvas

    def _draw_hud(self, angle: float, bloom: float, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {angle % 360:06.2f}°   bloom {bloom:4.0%}", HUD_DIM),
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
        started = time.perf_counter()
        canvas = painter.draw(seconds)
        painter.scene.adapt(time.perf_counter() - started)
        present(window, canvas, size)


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
    parser = argparse.ArgumentParser(description="Dönen lilyum buketi ve mavi kelebek")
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
