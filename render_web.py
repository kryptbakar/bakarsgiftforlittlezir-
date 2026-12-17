"""Renders the three Python pieces into the videos the website plays.

    python render_web.py lilies phone   out_folder
    python render_web.py willow desktop out_folder
    python render_web.py ring   phone   out_folder

Needs: numpy, pygame, and ffmpeg on the PATH. lily_bouquet.py, willow_swing.py and
diamond_ring.py are imported, never changed.
Writes <piece>-<shape>-bloom.mp4 (it builds itself, once) and <piece>-<shape>-loop.mp4
(it carries on, forever), plus a matching poster image.
"""
from __future__ import annotations

import importlib
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

SIZES = {"phone": (1080, 2340), "desktop": (2560, 1440)}
# Drawn at SIZES, sent at this width: small enough to stream on mobile internet.
WEB_WIDTH = {"phone": 720, "desktop": 1600}
MODULES = {"lilies": "lily_bouquet", "willow": "willow_swing", "ring": "diamond_ring"}

# view: how much of the scene fits across. letter: letter size in pixels. crf: quality (lower = better).
# shine: the brightness that becomes full white (lower = brighter).
# For the lilies, the website's script.js repeats size and view so its butterfly lines up with the video's.
LOOKS = {
    ("lilies", "phone"): dict(view=6.7, zoom=2.3, letter=10, crf=31),
    ("lilies", "desktop"): dict(view=17.0, zoom=1.85, letter=10, crf=31),
    ("willow", "phone"): dict(view=6.5, letter=13, crf=33),
    ("willow", "desktop"): dict(view=15.0, letter=13, crf=33),
    ("ring", "phone"): dict(view=0.64, letter=11, crf=30, shine=0.70),
    ("ring", "desktop"): dict(view=0.21, letter=10, crf=30, shine=0.70),
}


def make_painter(piece: str, shape: str):
    art = importlib.import_module(MODULES[piece])
    look = LOOKS[piece, shape]
    width, height = SIZES[shape]
    if piece == "lilies":
        prepare_lilies(art, look)
    elif piece == "willow":
        art.VIEW_WIDTH = look["view"]
    else:
        art.RING_SCREEN_WIDTH = look["view"]
        if shape == "desktop":      # dust and sparkle sized by the ring, not by the wide canvas
            art.INTRO_DOT_SIZE *= 0.55
            art.BURST_DUST_SIZE *= 0.55
            art.BURST_REACH *= 0.6
            art.FLARE_SIZE *= 0.6
    art.BACKGROUND = (0, 0, 0)  # pure black: the only black every browser shows the same in video and page
    art.CHAR_SIZE = look["letter"] * art.WIDTH / width
    art.Painter._draw_hud = lambda *_: None
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    return art, art.Painter(width, height)


def prepare_lilies(art, look: dict) -> None:
    class SnugIntro(art.Intro):
        """Sizes the flying dust by the bouquet, not by the canvas, so wide screens don't scatter it."""

        def __init__(self, size, *rest):
            super().__init__((round(size[0] * 1080 / art.WIDTH), size[1]), *rest)
            self.size = size

    art.WIDTH = round(1080 * look["view"] / 6.7)
    art.VIEW_WIDTH = look["view"]
    art.CLOSEUP_ZOOM = look["zoom"]
    art.INTRO_DOTS = round(40000 * max(1.0, art.WIDTH / 1080 / 1.2))
    art.Intro = SnugIntro


def timing(piece: str) -> tuple[int, int, int]:
    """Frames per second, first frame of the loop, last frame."""
    art = importlib.import_module(MODULES[piece])
    if piece == "ring":     # the sparkle burst belongs to the build-up; then one full turn
        start = round((art.INTRO_SECONDS + art.BURST_SECONDS) * art.FPS)
        return art.FPS, start, start + round(360 / abs(art.ROTATION_SPEED) * art.FPS)
    start = round(art.INTRO_SECONDS * art.FPS)
    return art.FPS, start, start + round(art.LOOP_SECONDS * art.FPS)


def render_range(job) -> str:
    piece, shape, first, last, path = job
    art, painter = make_painter(piece, shape)
    w, h = SIZES[shape]
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(art.FPS), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", path],
        stdin=subprocess.PIPE)
    for i in range(first, last):
        ff.stdin.write(pygame.image.tobytes(painter.draw(i / art.FPS), "RGB"))
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")
    return path


def shine(look: dict) -> str:
    top = look.get("shine", 1.0)
    return f"colorlevels=rimax={top}:gimax={top}:bimax={top}"


def encode(parts: list[str], out: Path, look: dict, width: int) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-vf", f"{shine(look)},scale={width}:-2:flags=lanczos,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryslow", "-crf", str(look["crf"]), "-profile:v", "high",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
         "-an", "-movflags", "+faststart", str(out)], check=True)
    listing.unlink()


def main() -> None:
    piece, shape, folder = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    name, look = f"{piece}-{shape}", LOOKS[piece, shape]
    temp = folder / f"{name}-parts"
    temp.mkdir(parents=True, exist_ok=True)
    _, turn, total = timing(piece)
    cuts = sorted({*range(0, turn, 30), *range(turn, total, 30), total})
    jobs = [(piece, shape, a, b, str(temp / f"{a:04d}.mkv")) for a, b in zip(cuts, cuts[1:])]
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) // 3), maxtasksperchild=1) as pool:
        parts = []
        for path in pool.imap(render_range, jobs, chunksize=1):
            parts.append(path)
            print(f"{name}: {len(parts)}/{len(jobs)} parts", flush=True)
    split = cuts.index(turn)
    encode(parts[:split], folder / f"{name}-bloom.mp4", look, WEB_WIDTH[shape])
    encode(parts[split:], folder / f"{name}-loop.mp4", look, WEB_WIDTH[shape])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", parts[split], "-vf", f"{shine(look)},scale={WEB_WIDTH[shape]}:-2:flags=lanczos", "-frames:v", "1",
                    "-q:v", "4", str(folder / f"{name}-poster.jpg")], check=True)


if __name__ == "__main__":
    main()
