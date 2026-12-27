"""Render the illustrated visitor lists in docs with the terminal's own fish and font."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aquarium import palette as P
from aquarium.fishes import BETTAS
from aquarium.screen import Canvas
from aquarium.shot import Shooter
from aquarium.species import SPECIES


def plate(keys, cols, title, number):
    width, height = 46, 18
    rows = -(-len(keys) // cols)
    c = Canvas(width * cols + 2, height * rows + 6)
    c.clear(P.BG)
    c.text(3, 1, "KAIA // AQUARIUM", P.GREEN)
    c.text(22, 1, title, P.TEXT)
    c.text(c.w - 18, 1, f"FIELD GUIDE  {number:02d}", P.DIM)
    c.text(3, c.h - 2, ":visit NAME", P.AMBER)
    c.text(18, c.h - 2, "invite a fish", P.DIM)
    c.text(c.w - 24, c.h - 2, "--tour   meet them all", P.GREEN)
    for i, key in enumerate(keys):
        row, col = divmod(i, cols)
        x, y = 1 + col * width, 3 + row * height
        cy, cx = np.ogrid[:height - 1, :width - 1]
        light = np.exp(-((cx - width * .5) / (width * .4)) ** 2 - ((cy - 5) / 10) ** 2)
        c.bg[y:y + height - 1, x:x + width - 1] = P.PANEL + light[:, :, None] * (0, 20, 27)
        sp = SPECIES[key]
        fish = sp.build(1.15).picture(.17 + .28 * (i % 3), -1 if col == cols - 1 else 1)
        # Centre the ink, excluding padding reserved for swimming and diving.
        left = x + (width - 2 - fish.dx.min() - fish.dx.max()) // 2
        top = y + (14 - fish.dy.min() - fish.dy.max()) // 2
        c.stamp(fish, left, top)
        label = sp.name.removesuffix(" betta")
        c.text(x + 2, y + height - 3, key, P.GREEN)
        c.text(x + width - 3 - len(label), y + height - 3, label, P.TEXT)
    return c


if __name__ == "__main__":
    sh = Shooter()
    sh.save(plate(list(BETTAS), 2, "BETTAS", 1), ROOT / "docs/bettas.png")
    sh.save(plate([k for k in SPECIES if k not in BETTAS], 3, "VISITORS", 2), ROOT / "docs/visitors.png")
