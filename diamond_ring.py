from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
VIDEO_SCALE = 4 / 3
FPS = 30
VIDEO_FOLDER = "video"
ROTATION_SPEED = 40.0
START_ANGLE = 8.0
BACKGROUND = (5, 5, 5)

INTRO_SECONDS = 6.0
INTRO_FLIGHT = 0.17
INTRO_DOTS = 40000
INTRO_DOT_SIZE = 2.6
INTRO_DROP = 0.16
INTRO_COOLING = 0.22
PRINT_STAGES = ((0.00, 0.46), (0.48, 0.60), (0.62, 1.00))


R_BAND = 1.00
R_TUBE = 0.085
BAND_TAPER = 0.25
SHOULDER_LIFT = 0.025
SHOULDER_ANGLE = 16.0

GIRDLE_R = 0.48
TABLE_RATIO = 0.56
CROWN_RATIO = 0.33
PAVILION_RATIO = 0.86
GIRDLE_THICKNESS = 0.05
CULET_GAP = 0.02

PRONG_COUNT = 4
PRONG_R = 0.035

TILT_X = 16.0
TILT_Z = -6.0
CAMERA_DISTANCE = 14.0
RING_SCREEN_WIDTH = 0.64

CHAR_SIZE = 11
LINE_HEIGHT = 0.95
BOLD = True
SAMPLES_PER_CELL = 1.5
MIN_LEVEL = 0.02
CODE_RAMP = (
    ";",
    ";=;+",
    "=+()*",
    "cos()=sin()+",
    "tau*cos[]sin{}",
    "def{}np[]tau01",
    "np0{def}10[]1*",
)

AMBIENT = 0.16
LIGHTS = (
    ((-0.45, 0.80, 0.62), 0.50, 1.00),
    ((0.85, 0.15, 0.55), 0.20, 0.60),
    ((0.30, 0.55, -0.80), 0.12, 0.50),
)
METAL_SHININESS = 42.0
DIAMOND_SHININESS = 90.0
DIAMOND_IOR = 2.42
DIAMOND_BOUNCES = 5
EDGE_GAIN = 0.60
FACET_FLATNESS = 0.92
GLINT_THRESHOLD = 0.55
MAX_FLARES = 9
FLARE_SIZE = 250
FLARE_GAIN = 0.75
BLOOM_GAIN = 0.14

BURST_SECONDS = 2.6
BURST_DUST = 620
BURST_DUST_SIZE = 3.0
BURST_REACH = 0.50
BURST_FALL = 0.035
BURST_FLASH = 0.8
BURST_FLASH_SECONDS = 0.16

USERNAME = "halilcolak.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (150, 150, 150)
HUD_DIM = (95, 95, 95)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


CULET_Y = R_BAND + R_TUBE + CULET_GAP
GIRDLE_Y = CULET_Y + PAVILION_RATIO * GIRDLE_R
TABLE_Y = GIRDLE_Y + CROWN_RATIO * GIRDLE_R
CENTER_Y = 0.5 * (TABLE_Y - R_BAND - R_TUBE)
TAU = math.tau
METAL = -1


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


@dataclass
class Cloud:
    pos: np.ndarray
    nrm: np.ndarray
    fid: np.ndarray
    edge: np.ndarray

    @staticmethod
    def merge(parts: list["Cloud"]) -> "Cloud":
        return Cloud(*(np.concatenate([getattr(p, k) for p in parts])
                       for k in ("pos", "nrm", "fid", "edge")))


def tube(center, radius_a, radius_b, t_range, length, girth, spacing, side) -> Cloud:
    nt = max(8, int(math.ceil(length / spacing)))
    nv = max(8, int(math.ceil(girth / spacing)))
    t = np.linspace(*t_range, nt)
    v = np.linspace(0.0, TAU, nv, endpoint=False)
    t, v = (a.ravel() for a in np.meshgrid(t, v, indexing="ij"))
    side = np.asarray(side, float)
    h = 1e-4

    def surface(t, v):
        tangent = normalize(center(t + h) - center(t - h))
        outward = normalize(np.cross(tangent, side))
        return (center(t) + outward * (radius_a(t) * np.cos(v))[:, None]
                + side * (radius_b(t) * np.sin(v))[:, None])

    pos = surface(t, v)
    nrm = normalize(np.cross(surface(t + h, v) - surface(t - h, v),
                             surface(t, v + h) - surface(t, v - h)))
    flip = np.einsum("ij,ij->i", nrm, pos - center(t)) < 0
    nrm[flip] *= -1
    return Cloud(pos, nrm, np.full(len(pos), METAL), np.zeros(len(pos)))


def band(spacing: float) -> Cloud:
    def from_top(t):
        return (t + math.pi) % TAU - math.pi

    def lift(t):
        a = np.abs(from_top(t)) - math.radians(SHOULDER_ANGLE)
        return SHOULDER_LIFT * np.exp(-(a / math.radians(11.0)) ** 2)

    def center(t):
        r = R_BAND + lift(t)
        return np.stack([r * np.sin(t), r * np.cos(t), np.zeros_like(t)], axis=1)

    def radius(t):
        return R_TUBE * (1.0 - BAND_TAPER * np.exp(-(from_top(t) / math.radians(30.0)) ** 2))

    return tube(center, radius, lambda t: radius(t) * 1.15, (0.0, TAU),
                TAU * (R_BAND + R_TUBE) * 1.05, TAU * R_TUBE * 1.15, spacing, (0, 0, 1))


def prongs(spacing: float) -> Cloud:
    parts = []
    top_y = GIRDLE_Y + 0.42 * CROWN_RATIO * GIRDLE_R
    for i in range(PRONG_COUNT):
        a = TAU * (i + 0.5) / PRONG_COUNT
        radial = np.array([math.cos(a), 0.0, math.sin(a)])
        side = np.array([-math.sin(a), 0.0, math.cos(a)])
        base = (0.05, R_BAND + 0.4 * R_TUBE)
        low = (0.62 * GIRDLE_R, CULET_Y + 0.12 * GIRDLE_R)
        high = (1.16 * GIRDLE_R, GIRDLE_Y - 0.10 * GIRDLE_R)
        tip = (0.86 * GIRDLE_R, top_y)

        def center(t, radial=radial):
            b = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3)
            r, y = (sum(w * p[k] for w, p in zip(b, (base, low, high, tip))) for k in (0, 1))
            return r[:, None] * radial + y[:, None] * np.array([0.0, 1.0, 0.0])

        def radius(t):
            cap = np.sqrt(np.clip(1.0 - ((t - 0.93) / 0.07).clip(0, 0.995) ** 2, 0, 1))
            return PRONG_R * (1.15 - 0.25 * t) * cap

        parts.append(tube(center, radius, radius, (0.0, 1.0), 1.5 * GIRDLE_R + 0.25,
                          TAU * PRONG_R * 1.15, spacing, side))

    y = CULET_Y + 0.50 * (GIRDLE_Y - CULET_Y)
    r = 0.50 * GIRDLE_R + PRONG_R * 1.6

    def collar(t):
        return np.stack([r * np.cos(t), np.full_like(t, y), r * np.sin(t)], axis=1)

    def thin(t):
        return np.full_like(t, PRONG_R * 0.75)

    parts.append(tube(collar, thin, thin, (0.0, TAU), TAU * r * 1.1,
                      TAU * PRONG_R * 0.75, spacing, (0, 1, 0)))
    return Cloud.merge(parts)


def facet(p0, p1, p2, normal, spacing, fid=0, edges=(True, True, True)) -> Cloud:
    p = np.array([p0, p1, p2], float)
    longest = max(np.linalg.norm(p[i] - p[i - 1]) for i in range(3))
    n = max(2, int(math.ceil(longest / spacing)))
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = i + j <= n
    i, j = i[keep], j[keep]
    bary = np.stack([i, j, n - i - j], axis=1) / n

    area2 = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
    lengths = np.array([np.linalg.norm(p[(k + 1) % 3] - p[(k + 2) % 3]) for k in range(3)])
    dist = np.where(edges, bary * (area2 / lengths), np.inf).min(axis=1)
    count = len(bary)
    return Cloud(bary @ p, np.tile(normal, (count, 1)), np.full(count, fid),
                 np.clip(1.0 - dist / (1.9 * spacing), 0.0, 1.0))


def diamond(spacing: float) -> tuple[Cloud, np.ndarray, np.ndarray]:
    half = 0.5 * GIRDLE_THICKNESS * GIRDLE_R
    top_y, low_y = GIRDLE_Y + half, GIRDLE_Y - half
    table_r = TABLE_RATIO * GIRDLE_R
    cos_half = math.cos(TAU / 16)

    def at(r, y, sixteenth):
        a = TAU * sixteenth / 16
        return np.array([r * math.cos(a), y, r * math.sin(a)])

    star_r = 0.5 * (table_r + GIRDLE_R) * 1.03
    star_y = TABLE_Y + (star_r * cos_half - table_r) * (top_y - TABLE_Y) / (GIRDLE_R - table_r)
    lower_r = 0.24 * GIRDLE_R
    lower_y = CULET_Y + lower_r * cos_half * (low_y - CULET_Y) / GIRDLE_R

    table = [at(table_r, TABLE_Y, 2 * k) for k in range(8)]
    star = [at(star_r, star_y, 2 * k + 1) for k in range(8)]
    lower = [at(lower_r, lower_y, 2 * k + 1) for k in range(8)]
    g_top = [at(GIRDLE_R, top_y, j) for j in range(16)]
    g_low = [at(GIRDLE_R, low_y, j) for j in range(16)]
    culet = np.array([0.0, CULET_Y, 0.0])
    crown_mid = np.array([0.0, TABLE_Y, 0.0])

    polygons: list[list[np.ndarray]] = []
    for k in range(8):
        n = (k + 1) % 8
        g0, g1, g2 = 2 * k, 2 * k + 1, (2 * k + 2) % 16
        polygons += [
            [table[k], table[n], star[k]],
            [table[k], star[k - 1], g_top[g0], star[k]],
            [star[k], g_top[g0], g_top[g1]],
            [star[k], g_top[g1], g_top[g2]],
            [g_top[g0], g_top[g1], g_low[g1], g_low[g0]],
            [g_top[g1], g_top[g2], g_low[g2], g_low[g1]],
            [culet, lower[k - 1], g_low[g0], lower[k]],
            [lower[k], g_low[g0], g_low[g1]],
            [lower[k], g_low[g1], g_low[g2]],
        ]

    inside = np.array([0.0, GIRDLE_Y, 0.0])
    parts, normals, offsets = [], [], []

    def outward(a, b, c):
        n = normalize(np.cross(b - a, c - a))
        return n if n @ (a - inside) > 0 else -n

    for fid, poly in enumerate(polygons):
        n = outward(*poly[:3])
        normals.append(n)
        offsets.append(n @ poly[0])
        if len(poly) == 3:
            is_star = fid % 9 == 0
            parts.append(facet(*poly, n, spacing, fid, (not is_star, False, is_star)))
        else:
            a, b, c, d = poly
            parts.append(facet(a, b, c, n, spacing, fid, (True, False, True)))
            parts.append(facet(a, c, d, n, spacing, fid, (True, True, False)))

    fid, up = len(polygons), np.array([0.0, 1.0, 0.0])
    normals.append(up)
    offsets.append(TABLE_Y)
    for k in range(8):
        parts.append(facet(crown_mid, table[k], table[(k + 1) % 8], up, spacing, fid,
                           (True, False, False)))
    return Cloud.merge(parts), np.array(normals), np.array(offsets)


LIGHT_DIRS = normalize(np.array([l[0] for l in LIGHTS], float))
LIGHT_DIFFUSE = np.array([l[1] for l in LIGHTS])
LIGHT_SPECULAR = np.array([l[2] for l in LIGHTS])


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def studio(d: np.ndarray) -> np.ndarray:
    overhead = smoothstep(0.45, 0.75, d[:, 1]) * 0.55
    strips = smoothstep(0.55, 0.95, np.cos(5.0 * np.arctan2(d[:, 0], d[:, 2]))) * 0.45
    strips *= smoothstep(-0.55, 0.15, d[:, 1])
    lamps = (np.maximum(d @ LIGHT_DIRS.T, 0.0) ** 24) @ LIGHT_SPECULAR
    return 0.03 + overhead + strips + lamps


def blinn_phong(nrm, view, shininess):
    ndl = np.maximum(nrm @ LIGHT_DIRS.T, 0.0)
    half = normalize(LIGHT_DIRS[None, :, :] + view[:, None, :])
    ndh = np.maximum(np.einsum("ij,ikj->ik", nrm, half), 0.0)
    return ndl @ LIGHT_DIFFUSE, (ndh ** shininess * (ndl > 0)) @ LIGHT_SPECULAR


def internal_light(pos, nrm, view, planes_n, planes_d) -> np.ndarray:
    eta = 1.0 / DIAMOND_IOR
    cos_i = np.einsum("ij,ij->i", nrm, view)
    cos_t = np.sqrt(1.0 - eta ** 2 * (1.0 - cos_i ** 2))
    ray = -eta * view + (eta * cos_i - cos_t)[:, None] * nrm
    org = pos.copy()
    light = np.zeros(len(pos))
    alive = np.arange(len(pos))

    for _ in range(DIAMOND_BOUNCES):
        if not len(alive):
            break
        o, r = org[alive], ray[alive]
        speed = r @ planes_n.T
        gap = np.maximum(planes_d - o @ planes_n.T, 0.0)
        dist = np.where(speed > 1e-6, gap / np.maximum(speed, 1e-6), np.inf)
        hit = dist.argmin(axis=1)
        rows = np.arange(len(alive))
        n, c = planes_n[hit], speed[rows, hit]
        o = o + r * dist[rows, hit][:, None]

        k = 1.0 - DIAMOND_IOR ** 2 * (1.0 - c ** 2)
        out = k > 0
        if out.any():
            exit_dir = (DIAMOND_IOR * r[out]
                        + (np.sqrt(k[out]) - DIAMOND_IOR * c[out])[:, None] * n[out])
            light[alive[out]] = studio(exit_dir)
        org[alive] = o
        ray[alive] = r - 2.0 * c[:, None] * n
        alive = alive[~out]
    light[alive] = 0.10
    return light


@dataclass
class Frame:
    rows: np.ndarray
    cols: np.ndarray
    level: np.ndarray
    glints: int
    flares: list[tuple[float, float, float]]


def rotation_matrix(angle_deg: float) -> np.ndarray:
    (cy, sy), (cx, sx), (cz, sz) = ((math.cos(math.radians(a)), math.sin(math.radians(a)))
                                    for a in (angle_deg, TILT_X, TILT_Z))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ rz @ ry


class Intro:
    def __init__(self, size: tuple[int, int], streams: np.ndarray, arrive: np.ndarray,
                 weight: np.ndarray, dots: int):
        rng = np.random.default_rng(5)
        self.size = size
        ids, index = np.unique(streams, return_inverse=True)
        angle = rng.uniform(0, TAU, len(ids))
        way = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        half = np.array(size) / 2
        reach = ((half + 0.20 * size[0]) / np.maximum(np.abs(way), 1e-6)).min(axis=1)
        origin = half + way * reach[:, None]
        jitter = rng.uniform(-0.004, 0.004, len(streams))
        self.arrive = INTRO_FLIGHT + np.clip(arrive + jitter, 0.0, 1.0) * (1.0 - INTRO_FLIGHT)
        dots = int(dots * min(1.0, 1.2 * size[0] / WIDTH))
        self.pick = np.argsort(rng.random(len(streams)) / weight)[:dots]
        self.start = origin[index[self.pick]] + rng.normal(0, 0.06 * size[0], (len(self.pick), 2))
        self.above = np.stack([rng.normal(0, 0.035 * size[0], len(self.pick)),
                               -INTRO_DROP * size[1] * rng.uniform(0.7, 1.3, len(self.pick))], axis=1)

    def age(self, t: float) -> np.ndarray:
        return (t - self.arrive) * INTRO_SECONDS

    def flying(self, t: float) -> np.ndarray:
        p = 1.0 + (t - self.arrive[self.pick]) / INTRO_FLIGHT
        return np.flatnonzero((p > 0) & (p < 1))

    def draw(self, canvas: pygame.Surface, t: float, fly: np.ndarray,
             target: np.ndarray, color: np.ndarray) -> None:
        p = (1.0 + (t - self.arrive[self.pick[fly]]) / INTRO_FLIGHT)[:, None]
        xy = ((1 - p) ** 2 * self.start[fly] + 2 * p * (1 - p) * (target + self.above[fly])
              + p ** 2 * target)
        x, y = np.rint(xy).astype(np.int64).T
        shade = np.clip(color * (0.40 + 0.60 * p), 0, 255).astype(np.uint32)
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
        self.cols, self.rows = width // cell_w, height // cell_h
        self.off_x = (width - self.cols * cell_w) / 2
        self.off_y = (height - self.rows * cell_h) / 2
        self.cx, self.cy = width / 2, height / 2
        scale = RING_SCREEN_WIDTH * width / (2.0 * (R_BAND + R_TUBE))
        self.focal = scale * CAMERA_DISTANCE
        spacing = cell_w / scale / SAMPLES_PER_CELL

        stone, self.planes_n, self.planes_d = diamond(spacing)
        self.planes_d = self.planes_d - self.planes_n[:, 1] * CENTER_Y
        self.cloud = Cloud.merge([band(spacing), prongs(spacing), stone])
        self.intro = Intro((width, height), *self._intro_plan(), INTRO_DOTS)
        self.cloud.pos[:, 1] -= CENTER_Y
        self.pos32 = self.cloud.pos.astype(np.float32)
        self.nrm32 = self.cloud.nrm.astype(np.float32)

    def _intro_plan(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = self.cloud.pos.T
        stone = self.cloud.fid != METAL
        ring = ~stone & (np.hypot(x, y) < R_BAND + SHOULDER_LIFT + R_TUBE) & (np.abs(z) < R_TUBE * 1.3)
        part = np.where(ring, 0, np.where(stone, 2, 1))
        arrive, layer = np.zeros(len(y)), np.zeros(len(y))
        for k, (begin, end) in enumerate(PRINT_STAGES):
            h = y[part == k]
            h = (h - h.min()) / np.ptp(h)
            layer[part == k] = h
            arrive[part == k] = begin + (end - begin) * h
        stream = part * 1000 + np.floor(layer * 9).astype(int) * 3 + np.arange(len(y)) % 3
        return stream, arrive, np.where(part == 1, 2.0, 1.0)

    def intro_targets(self, angle: float, fly: np.ndarray) -> np.ndarray:
        p = self.cloud.pos[self.intro.pick[fly]] @ rotation_matrix(angle).T
        zoom = self.focal / (CAMERA_DISTANCE - p[:, 2])
        return np.stack([self.cx + zoom * p[:, 0], self.cy - zoom * p[:, 1]], axis=1)

    def stone_center(self, angle: float) -> tuple[float, float]:
        p = rotation_matrix(angle) @ np.array([0.0, GIRDLE_Y - CENTER_Y, 0.0])
        zoom = self.focal / (CAMERA_DISTANCE - p[2])
        return self.cx + zoom * p[0], self.cy - zoom * p[1]

    def render(self, angle: float, age: np.ndarray | None = None, flash: float = 0.0) -> Frame:
        rot = rotation_matrix(angle)
        rot32 = rot.T.astype(np.float32)
        p, n = self.pos32 @ rot32, self.nrm32 @ rot32
        px, py, pz = p.T
        nx, ny, nz = n.T

        depth = CAMERA_DISTANCE - pz
        visible = nz * depth - nx * px - ny * py > 1e-4
        if age is not None:
            visible &= age >= 0
        front = np.flatnonzero(visible)
        depth = depth[front]
        zoom = self.focal / depth
        col = np.floor((self.cx - self.off_x + zoom * px[front]) / self.cell_w).astype(np.int64)
        row = np.floor((self.cy - self.off_y - zoom * py[front]) / self.cell_h).astype(np.int64)
        ok = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        cell = row[ok] * self.cols + col[ok]
        depth, front = depth[ok], front[ok]

        zbuf = np.full(self.rows * self.cols, np.inf, dtype=np.float32)
        np.minimum.at(zbuf, cell, depth)
        winner = np.full(self.rows * self.cols, -1, dtype=np.int64)
        nearest = depth == zbuf[cell]
        winner[cell[nearest]] = front[nearest]
        cells = np.flatnonzero(winner >= 0)
        pts = winner[cells]

        level, spark = self._shade(pts, rot)
        fid = self.cloud.fid[pts]
        is_glint = (spark > GLINT_THRESHOLD) & (fid != METAL)
        level = np.where(is_glint, 1.0, level)
        if age is not None:
            level = np.maximum(level, np.exp(-age[pts] / INTRO_COOLING))
        rows, cols = np.divmod(cells, self.cols)
        level = np.where(fid != METAL, np.minimum(level + flash, 1.0), level)
        flares = self._flares(rows[is_glint], cols[is_glint], spark[is_glint], fid[is_glint])
        seen = level > MIN_LEVEL
        return Frame(rows[seen], cols[seen], level[seen], int(is_glint.sum()), flares)

    def _shade(self, pts: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local, local_n = self.cloud.pos[pts], self.cloud.nrm[pts]
        pos, nrm = local @ rot.T, local_n @ rot.T
        view = normalize(np.array([0.0, 0.0, CAMERA_DISTANCE]) - pos)
        stone = self.cloud.fid[pts] != METAL
        level, spark = np.zeros(len(pts)), np.zeros(len(pts))
        mirror = 2.0 * np.einsum("ij,ij->i", nrm, view)[:, None] * nrm - view

        m = ~stone
        diff, spec = blinn_phong(nrm[m], view[m], METAL_SHININESS)
        level[m] = AMBIENT + 0.85 * diff + 0.60 * spec + 0.50 * studio(mirror[m])

        s = stone
        diff, spec = blinn_phong(nrm[s], view[s], DIAMOND_SHININESS)
        inner = internal_light(pos[s], nrm[s], view[s], self.planes_n @ rot.T, self.planes_d)
        raw = inner
        ids = self.cloud.fid[pts[s]]
        count = np.maximum(np.bincount(ids, minlength=len(self.planes_d)), 1)
        mean = np.bincount(ids, inner, minlength=len(self.planes_d)) / count
        inner = FACET_FLATNESS * mean[ids] + (1.0 - FACET_FLATNESS) * inner
        fresnel = 0.17 + 0.83 * (1.0 - np.einsum("ij,ij->i", nrm[s], view[s])) ** 5
        face = 0.18 * diff + fresnel * studio(mirror[s]) + (1.0 - fresnel) * 0.85 * inner
        level[s] = (0.04 + 1.15 * np.minimum(face, 1.0) ** 1.5 + spec
                    + EDGE_GAIN * self.cloud.edge[pts[s]])
        spark[s] = np.maximum(spec, (1.0 - fresnel) * raw)
        return np.clip(level, 0.0, 1.0), spark

    def _flares(self, rows, cols, spark, fid) -> list[tuple[float, float, float]]:
        chosen: list[tuple[float, float, float]] = []
        used: set[int] = set()
        for i in np.argsort(-spark, kind="stable"):
            if len(chosen) == MAX_FLARES:
                break
            if int(fid[i]) in used:
                continue
            x = self.off_x + (cols[i] + 0.5) * self.cell_w
            y = self.off_y + (rows[i] + 0.5) * self.cell_h
            if any(abs(x - a) + abs(y - b) < 5 * self.cell_w for a, b, _ in chosen):
                continue
            used.add(int(fid[i]))
            chosen.append((x, y, min(1.0, float(spark[i] - GLINT_THRESHOLD) / 0.6)))
        return chosen


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    path = pygame.font.match_font(FONT_NAMES, bold=bold)
    return pygame.font.Font(path, size)


def gray_for(level: np.ndarray) -> np.ndarray:
    return np.interp(level, (0.0, 0.26, 0.34, 0.74, 0.90), (51, 102, 170, 224, 255))


class Burst:
    def __init__(self, size: tuple[int, int]):
        rng = np.random.default_rng(8)
        self.size = size
        way = normalize(rng.normal(0, 1, (BURST_DUST, 3)))
        speed = rng.uniform(0.12, 1.0, BURST_DUST) ** 1.4
        self.way = way[:, :2] * speed[:, None] * BURST_REACH * size[0]
        self.way[:, 1] -= 0.10 * BURST_REACH * size[0]
        self.drift = rng.normal(0, 0.012 * size[0], BURST_DUST)
        self.life = rng.uniform(0.45, 1.0, BURST_DUST) * BURST_SECONDS
        self.shine = rng.uniform(0.55, 1.15, BURST_DUST)
        self.twinkle = rng.uniform(0, TAU, BURST_DUST)
        self.large = rng.random(BURST_DUST) < 0.22

    def flash(self, since: float) -> float:
        return BURST_FLASH * math.exp(-since / BURST_FLASH_SECONDS)

    def draw(self, canvas: pygame.Surface, since: float, center: tuple[float, float]) -> None:
        left = np.clip(1.0 - since / self.life, 0.0, 1.0)
        spread = 1.0 - math.exp(-3.4 * since)
        x = center[0] + self.way[:, 0] * spread + self.drift * since
        y = center[1] + self.way[:, 1] * spread + BURST_FALL * self.size[1] * since ** 2 * 0.5
        light = self.shine * left ** 0.8 * (0.72 + 0.28 * np.sin(self.twinkle + 11.0 * since))
        gray = (255 * np.clip(light, 0.0, 1.0)).astype(np.uint32)
        small = max(1, round(BURST_DUST_SIZE * self.size[0] / WIDTH))
        x, y = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
        pixels = pygame.surfarray.pixels2d(canvas)
        for size, chosen in ((small, ~self.large), (small + 1, self.large)):
            ok = chosen & (gray > 12) & (x >= 0) & (y >= 0)
            ok &= (x < self.size[0] - size) & (y < self.size[1] - size)
            for dx in range(size):
                for dy in range(size):
                    spot = x[ok] + dx, y[ok] + dy
                    pixels[spot] = np.maximum(pixels[spot] & 0xFFFFFF, gray[ok] * 0x010101)
        del pixels


class Painter:
    SHADES = 32
    FLARE_STEPS = 12

    def __init__(self, width: int, height: int):
        self.k = width / WIDTH
        self.size = (width, height)
        self.canvas = pygame.Surface(self.size, 0, 32)
        size = max(6, round(CHAR_SIZE * self.k))
        font = load_font(size, BOLD)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.hud_font = load_font(max(11, round(HUD_SIZE * self.k)))
        self.scene = Scene(width, height, self.cell_w, self.cell_h)
        self._build_atlas(font)
        self._build_flares()
        self.burst = Burst(self.size)

    def _build_atlas(self, font: pygame.font.Font) -> None:
        chars = sorted(set("".join(CODE_RAMP)))
        self.atlas = []
        for ch in chars:
            for shade in gray_for(np.linspace(0, 1, self.SHADES)):
                glyph = font.render(ch, True, (int(shade),) * 3)
                self.atlas.append(glyph.convert_alpha() if pygame.display.get_surface() else glyph)
        longest = max(map(len, CODE_RAMP))
        self.ramp_len = np.array([len(s) for s in CODE_RAMP])
        self.ramp = np.zeros((len(CODE_RAMP), longest), dtype=np.int64)
        for i, text in enumerate(CODE_RAMP):
            self.ramp[i, :len(text)] = [chars.index(c) for c in text]

    def _build_flares(self) -> None:
        self.flares = []
        for step in range(1, self.FLARE_STEPS + 1):
            s = step / self.FLARE_STEPS
            half = max(6, int(0.5 * FLARE_SIZE * self.k * (0.35 + 0.65 * s)))
            x = np.abs(np.arange(-half, half + 1)) / half
            thin = np.exp(-(x * half / max(0.9, 1.7 * self.k)) ** 2)
            ray = np.exp(-4.5 * x) * (1.0 - x)
            glow = np.exp(-(x / 0.16) ** 2)
            img = ray[:, None] * thin[None] + 0.75 * thin[:, None] * ray[None]
            img += 0.40 * glow[:, None] * glow[None]
            img = np.clip(img * FLARE_GAIN * (0.35 + 0.65 * s), 0, 1) * 255
            self.flares.append(pygame.surfarray.make_surface(
                np.repeat(img.astype(np.uint8)[:, :, None], 3, axis=2)))

        half = int(0.42 * self.size[0])
        x = np.abs(np.arange(-half, half + 1)) / half
        radius = np.hypot(x[:, None], x[None])
        glow = 0.60 * np.exp(-(radius / 0.22) ** 2) + 0.22 * np.exp(-(radius / 0.48) ** 2)
        thin = np.exp(-(x * half / (3.0 * self.k)) ** 2)
        ray = np.exp(-3.6 * x) * (1.0 - x)
        glow = glow * np.clip(1.0 - radius, 0, 1) + 0.7 * (ray[:, None] * thin[None] + thin[:, None] * ray[None])
        image = (255 * np.clip(glow, 0, 1)).astype(np.uint8)
        self.flash_sprite = pygame.surfarray.make_surface(np.repeat(image[:, :, None], 3, axis=2))

    def draw(self, seconds: float) -> pygame.Surface:
        angle = START_ANGLE + ROTATION_SPEED * (seconds - INTRO_SECONDS)
        intro, t = self.scene.intro, seconds / INTRO_SECONDS if INTRO_SECONDS > 0 else 1.0
        since = seconds - INTRO_SECONDS
        bursting = INTRO_SECONDS > 0 and 0 <= since < BURST_SECONDS
        flash = self.burst.flash(since) if bursting else 0.0
        frame = self.scene.render(angle, intro.age(t) if t < 1 else None, flash)
        self.canvas.fill(BACKGROUND)
        self._draw_bloom(frame)
        letters = self._draw_letters(frame)
        if t < 1:
            fly = intro.flying(t)
            metal = self.scene.cloud.fid[intro.pick[fly]] == METAL
            color = np.where(metal[:, None], (190.0, 190.0, 190.0), (255.0, 255.0, 255.0))
            intro.draw(self.canvas, t, fly, self.scene.intro_targets(angle, fly), color)
        for x, y, strength in frame.flares:
            sprite = self.flares[min(self.FLARE_STEPS - 1, int(strength * self.FLARE_STEPS))]
            w, h = sprite.get_size()
            self.canvas.blit(sprite, (int(x - w / 2), int(y - h / 2)),
                             special_flags=pygame.BLEND_RGB_ADD)
        if bursting:
            center = self.scene.stone_center(angle)
            self._draw_flash(center, flash)
            self.burst.draw(self.canvas, since, center)
        self._draw_hud(angle, frame.glints, letters)
        return self.canvas

    def _draw_flash(self, center: tuple[float, float], flash: float) -> None:
        if flash < 0.02:
            return
        sprite = self.flash_sprite.copy()
        sprite.fill((int(255 * flash),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        w, h = sprite.get_size()
        self.canvas.blit(sprite, (int(center[0] - w / 2), int(center[1] - h / 2)),
                         special_flags=pygame.BLEND_RGB_ADD)

    def _draw_letters(self, frame: Frame) -> int:
        tier = np.minimum((frame.level * len(CODE_RAMP)).astype(np.int64), len(CODE_RAMP) - 1)
        char = self.ramp[tier, (frame.cols + 5 * frame.rows) % self.ramp_len[tier]]
        shade = np.rint(frame.level * (self.SHADES - 1)).astype(np.int64)
        index = (char * self.SHADES + shade).tolist()
        xs = (self.scene.off_x + frame.cols * self.cell_w).astype(np.int64).tolist()
        ys = (self.scene.off_y + frame.rows * self.cell_h).astype(np.int64).tolist()
        atlas = self.atlas
        self.canvas.blits([(atlas[i], (x, y)) for i, x, y in zip(index, xs, ys)], False)
        return len(index)

    def _draw_bloom(self, frame: Frame) -> None:
        sc = self.scene
        grid = np.zeros((sc.cols, sc.rows))
        grid[frame.cols, frame.rows] = np.clip(frame.level - 0.62, 0, None) / 0.38
        kernel = np.exp(-(np.arange(-5, 6) / 2.4) ** 2)
        kernel /= kernel.sum()
        for axis in (0, 1):
            grid = sum(w * np.roll(grid, o, axis) for w, o in zip(kernel, range(-5, 6)))
        rgb = np.repeat((np.clip(grid * BLOOM_GAIN, 0, 1) * 255).astype(np.uint8)[:, :, None], 3, 2)
        glow = pygame.transform.smoothscale(pygame.surfarray.make_surface(rgb),
                                            (sc.cols * self.cell_w, sc.rows * self.cell_h))
        self.canvas.blit(glow, (int(sc.off_x), int(sc.off_y)), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_hud(self, angle: float, glints: int, letters: int) -> None:
        font, margin = self.hud_font, round(HUD_MARGIN * self.k)
        line = round(font.get_linesize() * 1.25)
        lines = ((USERNAME, HUD_COLOR),
                 (f"rotation {angle % 360:06.2f}°   glints {glints:,}", HUD_DIM),
                 (f"letters {letters:,}", HUD_DIM))
        top = self.size[1] - margin - line * len(lines)
        for i, (s, color) in enumerate(lines):
            self.canvas.blit(font.render(s, True, color), (margin, top + i * line))


class Exporter:
    MODES = {
        "lossless": ("libx264rgb", "rgb24", ["-qp", "0", "-preset", "veryfast"]),
        "social": ("libx264", "yuv420p",
                   ["-crf", "8", "-preset", "slow", "-movflags", "+faststart"]),
    }

    def __init__(self, mode: str):
        import imageio.v2 as imageio
        codec, pixfmt, params = self.MODES[mode]
        self.total = round((INTRO_SECONDS + 360.0 / abs(ROTATION_SPEED)) * FPS)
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
        print('Video kaydı için: pip install "imageio[ffmpeg]"')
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
    exporter = start_export(mode)
    if exporter is None:
        raise SystemExit(1)
    painter = Painter(width, height)
    try:
        while not exporter.step(painter):
            print(f"\rkare {exporter.index}/{exporter.total}", end="", flush=True)
    except BaseException:
        exporter.cancel()
        raise
    print(f"\nKaydedildi: {exporter.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kod karakterlerinden 3D pırlanta yüzük")
    parser.add_argument("--scale", type=float, default=VIDEO_SCALE, help="tuval ölçeği (0.5 = 540x960)")
    parser.add_argument("--export", choices=tuple(Exporter.MODES), help="tam turu kaydet ve çık")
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
