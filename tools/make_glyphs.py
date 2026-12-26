#!/usr/bin/env python3
"""How much of a cell each character covers, 4 by 8, for aquarium/glyphs.py: tools/make_glyphs.py

The fish are matched against this, so that the character in a cell has the shape of what is there.
Drawn from Maple Mono NF at a size where a cell is twice as high as it is wide; other monospaced
fonts are near enough."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from aquarium.shot import font  # noqa: E402

CHARS = " .,:;'`\"^~-_=+*!|/\\()<>[]{}coxsvO0%&8#@$°·"
CW, CH = 40, 80

f = font(round(CW / .6))
up = round((CH - sum(f.getmetrics())) / 2)
rows = []
for c in CHARS:
    im = Image.new("L", (CW, CH))
    ImageDraw.Draw(im).text((0, up), c, 255, f, features=["-calt", "-liga"])
    a = np.asarray(im, np.float32).reshape(8, CH // 8, 4, CW // 4).mean((1, 3)) / 255
    rows.append("".join("0123456789abcdef"[round(v * 15)] for v in a.ravel()))
out = ['"""How much of a cell each character covers, 4 across by 8 down, 0 to f. Written by tools/make_glyphs.py."""',
       f"CHARS = {CHARS!r}", "COVER = ("]
out += [f'    "{r}"' for r in rows] + [")", ""]
(HERE / "aquarium" / "glyphs.py").write_text("\n".join(out))
print(len(CHARS), "characters")
