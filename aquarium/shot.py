"""A canvas as a picture, drawn with the terminal's own font: for looking at frames without a terminal."""
from __future__ import annotations

import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import palette as P


@lru_cache(4)
def font(px: int):
    try:
        f = subprocess.run(["fc-match", "-f", "%{file}", P.MONO], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        f = ""
    return ImageFont.truetype(f, px) if f else ImageFont.load_default(px)


class Shooter:
    def __init__(self, cw=10, ch=20):
        self.cw, self.ch = cw, ch
        self.font = font(round(cw / .6))
        self.asc = round((ch - sum(self.font.getmetrics())) / 2)
        self.glyphs: dict[int, np.ndarray] = {}

    def glyph(self, k: int) -> np.ndarray:
        g = self.glyphs.get(k)
        if g is None:
            im = Image.new("L", (self.cw, self.ch))
            ImageDraw.Draw(im).text((0, self.asc), chr(k), 255, self.font, features=["-calt", "-liga"])
            g = self.glyphs[k] = np.asarray(im, np.float32)[..., None] / 255
        return g

    def array(self, c) -> np.ndarray:
        cw, ch = self.cw, self.ch
        out = np.repeat(np.repeat(c.bg, ch, 0), cw, 1).astype(np.float32)
        for y, x in zip(*np.nonzero(c.ch != 32)):
            g = self.glyph(int(c.ch[y, x]))
            box = out[y * ch:(y + 1) * ch, x * cw:(x + 1) * cw]
            box += (c.fg[y, x] - box) * g
        return np.clip(out, 0, 255).astype(np.uint8)

    def save(self, c, path):
        Image.fromarray(self.array(c)).save(path)
