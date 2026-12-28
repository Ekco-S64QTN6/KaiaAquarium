"""The tank itself: where the glass, the water and the sand are, the light and its day, the plants and what lies on the sand."""
from __future__ import annotations

import math
import random

import numpy as np

from . import palette as P
from . import sprites as S

# The Finnex runs its own day: how far through it, what it does to colours, the water at the top and
# at the bottom, how strong the rays are, and what the hour is called.
DAY = [
    (0.00, (.40, .58, .86), (7, 28, 50), (2, 10, 22), .14, "moonlight"),
    (0.20, (.40, .58, .86), (7, 28, 50), (2, 10, 22), .14, "moonlight"),
    (0.26, (.86, .62, .52), (74, 44, 40), (8, 22, 32), .35, "sunrise"),
    (0.33, (.98, .90, .80), (44, 92, 84), (5, 36, 42), .75, "sunrise"),
    (0.42, (1.0, 1.0, 1.0), (22, 104, 104), (4, 40, 48), 1.0, "daylight"),
    (0.66, (1.0, 1.0, 1.0), (22, 104, 104), (4, 40, 48), 1.0, "daylight"),
    (0.75, (1.0, .84, .66), (96, 66, 48), (8, 30, 40), .65, "sunset"),
    (0.82, (.70, .48, .62), (62, 28, 52), (6, 14, 30), .30, "sunset"),
    (0.89, (.40, .58, .86), (7, 28, 50), (2, 10, 22), .14, "moonlight"),
    (1.00, (.40, .58, .86), (7, 28, 50), (2, 10, 22), .14, "moonlight"),
]


class Light:
    """The planted light on its day and night ramp."""

    def __init__(self, phase: float, day_seconds: float):
        self.phase, self.day = phase % 1, day_seconds
        self.flash = np.zeros(3, np.float32)     # something else lighting the tank for a moment
        self.update(0)

    def update(self, dt: float):
        self.phase = (self.phase + dt / self.day) % 1 if self.day else self.phase
        a, b = next((a, b) for a, b in zip(DAY, DAY[1:]) if a[0] <= self.phase <= b[0])
        k = (self.phase - a[0]) / (b[0] - a[0])
        k = k * k * (3 - 2 * k)
        m = lambda i: np.array(P.mix(a[i], b[i], k), np.float32)
        self.flash *= math.exp(-dt * 1.6)
        self.tint = np.minimum(m(1) + self.flash / 255, 1.35)
        self.top, self.bottom = m(2) + self.flash * .35, m(3) + self.flash * .12
        self.rays = a[4] + (b[4] - a[4]) * k
        self.name = (a if k < .5 else b)[5]
        self.night = self.name == "moonlight"

    def clock(self) -> str:
        s = int(self.phase * 1440)
        return f"{s // 60:02d}:{s % 60:02d}"

    def jump(self):
        """On to the next part of the day."""
        for at in (.20, .33, .66, .82):
            if self.phase < at - .001:
                self.phase = at
                return
        self.phase = 0.0


class Layout:
    """Where everything is, for a screen of w by h. `panes` are the monitors it is spread over.

    The tank is the whole of it, unless `room` asks for the room around it too."""

    def __init__(self, w: int, h: int, panes: int = 1, room: bool = False):
        self.w, self.h, self.room = w, h, room
        self.panes = [(i * w // panes, (i + 1) * w // panes) for i in range(panes)]
        pane = w // panes
        roomy = h >= 34
        side = 0 if not room or pane < 100 or h < 30 else min(30, max(24, w // 12))
        self.left, self.right = side, side          # the room either side of the tank
        self.lid = 5 if h >= 46 else 3 if roomy else 1 if h >= 18 else 0
        self.stand = 4 if h >= 46 else 2 if roomy else 1
        self.x0, self.x1 = side + 1, w - side - 1   # inside the glass
        self.top = self.lid + 1                     # the row under the rim
        self.surface = self.top + (2 if roomy else 1)
        self.bottom = h - self.stand - 1            # the row of the bottom rim
        self.hud = h - 1
        if not room:
            self.lid = self.stand = self.x0 = self.top = self.surface = 0
            self.x1, self.bottom = w, h
        depth = self.bottom - self.surface
        self.sand = max(2, min(6, depth // 7))
        self.water = (self.x0, self.surface, self.x1, self.bottom)   # clip for what swims
        self.glass = (self.x0, self.top, self.x1, self.bottom)

    def pane_of(self, x):
        return next((p for p in self.panes if p[0] <= x < p[1]), self.panes[-1])


class Plants:
    """Every leaf of every plant as one set of cells, leaning with the current."""

    def __init__(self):
        self.rows: list[tuple] = []
        self.tips: list[tuple[float, float]] = []

    def add(self, x, y, ch, colour, flex, phase, z=0):
        self.rows.append((x, y, ord(ch), *colour, flex, phase, z))

    def bake(self):
        a = np.array(self.rows, np.float32).reshape(-1, 9)
        self.layers = {}
        for front in (False, True):
            cells = a[(a[:, 8] > .5) == front]
            x, y, ch, flex, phase = cells[:, [0, 1, 2, 6, 7]].T
            fg = cells[:, 3:6] * (1.12 if front else .92)
            self.layers[front] = (x, y.astype(int), ch.astype(np.uint32), fg, flex, phase + x * .045 - y * .16)
        self.rows.clear()

    def draw(self, c, t, tint, clip, front: bool, gust: float = 0.0):
        x, ys, ch, colour, flex, phase = self.layers[front]
        if not len(x):
            return
        lean = np.sin(t * .9 + phase) + .5 * np.sin(t * .37 + x * .02) + gust
        xs = np.rint(x + lean * flex).astype(int)
        ok = (xs >= clip[0]) & (xs < clip[2]) & (ys >= clip[1]) & (ys < clip[3])
        if not ok.all():
            xs, ys, ch, colour = xs[ok], ys[ok], ch[ok], colour[ok]
        fg = colour * tint
        c.bg[ys, xs] = c.bg[ys, xs] * .72 + fg * (.2 if front else .13)
        c.ch[ys, xs], c.fg[ys, xs] = ch, fg

    # -- the three she has

    def bacopa(self, x, floor, height, rng, z=0):
        """Straight stems with pairs of small round leaves."""
        ph, tone = rng.random() * 6, rng.uniform(.8, 1.15)
        for i in range(height):
            y, f = floor - 1 - i, i / max(8, height) * 1.9
            k = .55 + .6 * i / height
            leaf = P.scale(P.mix(P.rgb("3f9c4d"), P.rgb("b9f26d"), i / height), tone * min(1, k + .15))
            stem = P.scale(P.rgb("4f7d43"), tone)
            if i == height - 1:
                for dx, ch in ((-1, "\\"), (0, "|"), (1, "/")):
                    self.add(x + dx, y, ch, leaf, f, ph, z)
                self.tips.append((x, y))
            elif i % 2:
                for dx, ch in ((-2, "("), (-1, "_"), (0, "|"), (1, "_"), (2, ")")):
                    self.add(x + dx, y, ch, stem if dx == 0 else leaf, f, ph, z)
            else:
                self.add(x, y, "|", stem, f, ph, z)
                if i:
                    self.add(x - 1, y, "`", leaf, f, ph, z)
                    self.add(x + 1, y, "'", leaf, f, ph, z)

    def java_fern(self, x, floor, size, rng, z=0):
        """Long narrow leaves arching out of one rhizome, with dark spots under the old ones."""
        n = max(5, int(size * .9))
        for j in range(n):
            a = -1 + 2 * (j + rng.uniform(.1, .9)) / n
            length = size * rng.uniform(.62, 1.05) * (1 - .3 * abs(a))
            ph, tone = rng.random() * 6, rng.uniform(.65, 1.1)
            px, last = x + a * 1.5, None
            for i in range(int(length)):
                u = i / length
                nx = x + a * (1.5 + size * .85 * u ** 1.6)
                slope = nx - px
                ch = "|" if abs(slope) < .34 else ("/" if slope > 0 else "\\") if abs(slope) < 1.4 else "-"
                col = P.scale(P.mix(P.rgb("1f6b46"), P.rgb("5fd07a"), u), tone)
                if rng.random() < .03 and u > .3:
                    ch, col = "%", P.rgb("7a5a34")
                f = u ** 1.4 * 1.5
                self.add(nx, floor - 1 - i, ch, col, f, ph, z)
                if .15 < u < .8 and size > 9:
                    self.add(nx + (1 if a >= 0 else -1), floor - 1 - i, ")" if a >= 0 else "(", P.scale(col, .72), f, ph, z)
                px, last = nx, floor - 1 - i
            if last is not None:
                self.tips.append((px, last))
        for dx in range(-3, 4):
            self.add(x + dx, floor - 1, "=" if dx % 2 else "~", P.rgb("4a5a2f"), 0, 0, z)

    def anubias(self, x, floor, leaves, rng, z=0):
        """Broad dark leaves on short stalks, tied to the wood."""
        for j in range(leaves):
            a = -1 + 2 * (j + .5) / leaves
            up = int(rng.uniform(2, 5.5) + 3.2 * (1 - abs(a)))
            cx, cy = x + a * (4 + leaves * .9), floor - 1 - up
            tone, ph = rng.uniform(.7, 1.1), rng.random() * 6
            for i in range(up):
                self.add(x + (cx - x) * i / up, floor - 1 - i, "/" if a > .2 else "\\" if a < -.2 else "|",
                         P.scale(P.rgb("3d6b3a"), tone), .15 * i / up, ph, z)
            leaf = ((-1, "  .-.  "), (0, " /_:_\\ "), (1, " `._.' ")) if rng.random() < .5 else ((-1, " .---. "), (0, "(  :--)"), (1, " `---' "))
            edge, vein = P.scale(P.rgb("4fae62"), tone), P.scale(P.rgb("2f7f4f"), tone)
            for dy, row in leaf:
                for i, ch in enumerate(row):
                    if ch != " ":
                        self.add(cx - 3 + i, cy + dy, ch, vein if ch in ":_-" and dy == 0 else edge, .35, ph, z)


class City:
    """KAIA-opolis, sunk at the back, with somebody still up in some of the windows."""

    def __init__(self, x, floor, width, height, rng):
        self.cells = []
        self.windows = []
        cx = x
        while cx < x + width:
            w = rng.choice((4, 5, 6, 7))
            mid = 1 - abs((cx + w / 2 - x) / width * 2 - 1)
            h = max(3, int(height * (.35 + .65 * mid) * rng.uniform(.7, 1)))
            for i in range(h):
                for j in range(w):
                    edge = j in (0, w - 1)
                    self.cells.append((cx + j, floor - 1 - i, "|" if edge else " "))
                    if not edge and i % 2 and i < h - 1 and j % 2:
                        self.windows.append([cx + j, floor - 1 - i, rng.random() < .42, rng.uniform(4, 60)])
            for j in range(w):
                self.cells.append((cx + j, floor - 1 - h, "_"))
            if rng.random() < .4:
                self.cells += [(cx + w // 2, floor - 2 - h - k, "|") for k in range(rng.randint(1, 3))]
                self.windows.append([cx + w // 2, floor - 2 - h - 1, True, 1.2])
            cx += w + rng.choice((-1, 0, 0, 1))
        self.x, self.w, self.top = x, cx - x, floor - 1 - height
        self.sign = (x + (cx - x) // 2 - 1, floor - 2 - int(height * .55))
        self.rng = rng
        self.xs = np.array([a[0] for a in self.cells])
        self.ys = np.array([a[1] for a in self.cells])
        self.ch = np.array([ord(a[2]) for a in self.cells], np.uint32)
        self.party = 0.0

    def draw(self, c, dt, light, clip):
        k = light.tint
        fg = np.broadcast_to(np.float32(P.rgb("2f6a68")) * k, (len(self.xs), 3))
        fill = np.broadcast_to(light.bottom * .55 + np.float32((2, 6, 8)), (len(self.xs), 3))
        c.cells(self.xs, self.ys, self.ch, fg, clip, fill)
        self.party = max(0, self.party - dt)
        for w in self.windows:
            w[3] -= dt * (12 if self.party else 1)
            if w[3] <= 0:
                w[2], w[3] = (not w[2] if w[1] > self.top + 1 else not w[2]), self.rng.uniform(.8, 1.6) if w[1] <= self.top else self.rng.uniform(6, 90)
            if w[2]:
                dim = .95 if light.night else .6
                c.text(w[0], w[1], ".", P.scale(P.YELLOW if (w[0] * 7 + w[1]) % 5 else P.CYAN, dim), clip=clip)
        x, y = self.sign
        for i, l in enumerate("KAIA"):
            c.text(x, y - 3 + i * 1, f" {l} ", P.scale(P.GREEN, 1 if light.night else .8), P.scale(P.GREEN, .12), clip=clip)


class Tank:
    def __init__(self, lay: Layout, rng: random.Random, light: Light):
        self.lay, self.rng, self.light = lay, rng, light
        self.x0, self.x1 = lay.x0, lay.x1
        w = lay.x1 - lay.x0
        X = np.arange(lay.w)
        a, b = rng.uniform(0, 6), rng.uniform(0, 6)
        rise = lay.sand * .5 * (.55 * np.sin(X * 2 * math.pi / max(70, w * .6) + a) + .45 * np.sin(X * 2 * math.pi / 37 + b))
        self.floor = np.clip(np.round(lay.bottom - lay.sand * .62 - rise * .8), lay.bottom - lay.sand, lay.bottom - 1).astype(int)
        self._sand()
        self.plants, self.decor, self.city = Plants(), [], None
        self.chest = self.machine = self.cave = self.sign = None
        self.level = 0.0          # rows of water taken out
        self.algae = 0.0          # 0 clear, 1 pea soup
        self.dug: list = []
        self._place(w)
        self.plants.bake()
        # Water colour varies by row. Only the moving beams need a full grid.
        rows = np.arange(lay.top, lay.bottom, dtype=np.float32)[:, None]
        depth = np.clip((rows - lay.surface) / max(1, lay.bottom - lay.surface), 0, 1)
        self.gradient = depth ** .7
        self.attenuation = 1 - .85 * depth
        self.columns = np.arange(lay.x0, lay.x1)
        self.beam_x = self.columns.astype(np.float32) + (rows - lay.top) * .55
        self.shafts = np.zeros((lay.h, lay.w), np.float32)

    def floor_at(self, x) -> int:
        return int(self.floor[int(min(max(x, self.x0), self.x1 - 1))])

    def _sand(self):
        lay, rng = self.lay, np.random.default_rng(self.rng.randrange(1 << 30))
        ys, xs = np.nonzero(np.arange(lay.h)[:, None] >= self.floor[None, :])
        m = (xs >= lay.x0) & (xs < lay.x1) & (ys < lay.bottom)
        self.sx, self.sy = xs[m], ys[m]
        n = len(self.sx)
        self.sch = np.array([ord(c) for c in " .,:'`. . ,"], np.uint32)[rng.integers(0, 11, n)]
        top = self.sy == self.floor[self.sx]
        self.sch[top] = np.array([ord(c) for c in ".,_.-~."], np.uint32)[rng.integers(0, 7, top.sum())]
        g = rng.uniform(.72, 1.08, n)[:, None] * np.where(top, 1.1, .8)[:, None]
        self.sfg = (np.float32(P.rgb("d8b98a")) * g).astype(np.float32)
        deep = (self.sy - self.floor[self.sx])[:, None]
        self.sbg = np.float32(P.rgb("5b4a35")) * (.82 - .1 * np.minimum(deep, 4))
        pebble = rng.random(n) < .012
        self.sch[pebble], self.sfg[pebble] = ord("o"), np.float32(P.rgb("8aa19c"))

    def _place(self, w):
        """What goes where. A small tank gets the plants and one thing to look at; a long one gets it all."""
        lay, rng, pl = self.lay, self.rng, self.plants
        room = lay.bottom - lay.surface
        tall = lambda f: max(4, int(room * f))
        spots = [("wood", 48), ("machine", 38), ("city", 44), ("cave", 21), ("chest", 17), ("sign", 15)]
        keep, used = [], 0
        for name, wide in spots:
            if room < 16 and name in ("machine", "city", "wood"):
                continue
            if used + wide <= w * .82:
                keep.append((name, wide))
                used += wide
        order = {"city": 0, "machine": 2, "wood": 1, "chest": 3, "cave": 4, "sign": 5}
        keep.sort(key=lambda s: order[s[0]])
        if len(lay.panes) > 1 and len(keep) > 3:       # nothing sits across the gap between two monitors
            keep = [k for k in keep if k[0] in ("sign", "wood", "city")] + [k for k in keep if k[0] not in ("sign", "wood", "city")]
        gap = (w - used) / (len(keep) + 1) if keep else w
        x, holes = lay.x0 + gap, []
        for name, wide in keep:
            left = int(x)
            for a, _ in lay.panes[1:]:
                if left < a + 2 and left + wide > a - 2:
                    left = a + 3 if a - left < wide / 2 else a - 3 - wide
            holes.append((left, wide))
            mid = left + wide // 2
            base = max(self.floor_at(left + 2), self.floor_at(mid), self.floor_at(left + wide - 3))
            if name == "city":
                self.city = City(left, min(self.floor_at(left), self.floor_at(left + wide)) + 1, wide - 4, tall(.42), rng)
            else:
                sp = {"wood": S.WOOD, "machine": S.MACHINE, "cave": S.ARCH, "chest": S.CHEST, "sign": S.SIGN}[name]
                y = base - sp.h + 1
                setattr(self, name if name != "wood" else "wood", (left, y))
                if name != "chest":
                    self.decor.append((sp, left, y))
                self._bed(left, sp.w, base)
                if name == "wood":
                    pl.anubias(left + 13, y + 6, 5, rng, 1)
                    pl.anubias(left + 33, y + 5, 6, rng, 1)
                    pl.java_fern(left + 23, y + 5, tall(.3), rng, 1)
                    self.flower = (left + 33, y - 4)
            x += wide + gap
        free = [a for a in range(lay.x0 + 3, lay.x1 - 3)
                if not any(l - 3 < a < l + ww + 2 for l, ww in holes)]
        if not hasattr(self, "wood"):
            mid = int(lay.x0 + w * .3)
            pl.anubias(mid, self.floor_at(mid), 5 if room > 12 else 3, rng, 1)
            self.flower = (mid, self.floor_at(mid) - 7)
        # bacopa in stands along the back, fern between
        n = max(2, w // 30)
        for i in range(n):
            cx = lay.x0 + (i + rng.uniform(.2, .8)) * w / n
            if rng.random() < .55:
                for k in range(rng.randint(3, 6) if w > 60 else 3):
                    bx = int(cx + (k - 2) * rng.uniform(4.4, 5.6))
                    if lay.x0 + 3 < bx < lay.x1 - 3:
                        pl.bacopa(bx, self.floor_at(bx), tall(rng.uniform(.26, .74)), rng, 0)
            else:
                pl.java_fern(int(cx), self.floor_at(cx), tall(rng.uniform(.28, .46)), rng, 0)
        for cx in rng.sample(free, min(len(free), max(1, w // 60))) if free else []:
            if rng.random() < .5:
                pl.java_fern(cx, self.floor_at(cx) + 1, tall(.2), rng, 1)
            else:
                r = rng.choice(S.ROCKS)
                self.decor.append((r, cx, self.floor_at(cx + r.w // 2) - r.h + 1))

    def _bed(self, left, wide, base):
        """Bank the sand up against something heavy, so it doesn't float."""
        a, b = max(self.x0, left - 1), min(self.x1, left + wide + 1)
        self.floor[a:b] = np.clip(np.maximum(self.floor[a:b], base - 1), 0, self.lay.bottom - 1)
        self.floor[a + 1:b - 1] = min(base, self.lay.bottom - 1)
        for i in range(1, self.lay.w):              # and let it slide: never a step steeper than one in four
            j = self.lay.w - 1 - i
            if i % 4 == 0:
                self.floor[i] = min(self.floor[i], self.floor[i - 4] + 1)
                self.floor[j] = min(self.floor[j], self.floor[j + 4] + 1)
            else:
                self.floor[i] = min(self.floor[i], self.floor[i - 1] + 1)
                self.floor[j] = min(self.floor[j], self.floor[j + 1] + 1)
        self._sand()

    # -- drawing

    def draw_water(self, c, t):
        lay, L = self.lay, self.light
        x0, x1, y0, y1 = lay.x0, lay.x1, lay.top, lay.bottom
        top, bottom = L.top, L.bottom
        if self.algae > .01:
            green = np.float32((26, 92, 30)) * L.tint
            top, bottom = top + (green - top) * self.algae * .8, bottom + (green * .8 - bottom) * self.algae * .75
        gradient = top + (bottom - top) * self.gradient
        # rays, leaning, slowly crossing one another
        u = self.beam_x
        r = np.sin(u * .11 + t * .21) + np.sin(u * .047 - t * .13 + 1.7) + .6 * np.sin(u * .23 + t * .34)
        beams = self.shafts[y0:y1, x0:x1]
        beams[:] = np.maximum(r - .7, 0) * L.rays * self.attenuation * (1 - .7 * self.algae)
        bg = c.bg[y0:y1, x0:x1]
        np.multiply(beams[..., None], L.tint * np.float32((13, 24, 22)), out=bg)
        bg += gradient[:, None]
        # the surface: a line that rocks, and air above it
        line = lay.surface + int(round(self.level))
        X = self.columns
        if not lay.room and line == y0:                        # full to the top: only the light, moving
            rows = np.arange(min(7, y1 - y0))[:, None]
            glow = np.exp(-rows / 2.6) * np.clip(.45 + .3 * np.sin(X * .19 + t * 1.3 - rows * .5) + .25 * np.sin(X * .083 - t * .9), 0, 1)
            c.bg[y0:y0 + len(rows), x0:x1] *= 1 + .34 * glow[..., None]
            return
        w = np.sin(X * .19 + t * 1.3) + .7 * np.sin(X * .083 - t * .9) + .4 * np.sin(X * .41 + t * 2.1)
        c.bg[y0:line, x0:x1] = P.scale(P.BG, 1.6) + L.top * (.16 if lay.room else .5)
        if line < y1:
            glint = np.clip(.5 + w * .35, .15, 1.25)[:, None]
            c.fg[line, x0:x1] = (np.float32(P.rgb("bff5ea")) * L.tint) * glint
            c.ch[line, x0:x1] = np.where(w > .9, ord("^"), np.where(w > -.2, ord("~"), np.where(w > -1.1, ord("-"), ord("_"))))
            c.bg[line, x0:x1] = L.top * (1.05 + .25 * glint)
        if line + 1 < y1:
            m = w > 1.15
            c.ch[line + 1, x0:x1][m] = ord("~")
            c.fg[line + 1, x0:x1][m] = np.float32(P.rgb("7fd0c8")) * L.tint * .7

    def draw_back(self, c, t, dt, gust):
        clip = self.lay.water
        if self.city:
            self.city.draw(c, dt, self.light, clip)
        self.plants.draw(c, t, self.light.tint, clip, False, gust)

    def draw_sand(self, c, t):
        k = self.light.tint
        X, Y = self.sx, self.sy
        ca = np.clip(np.sin(X * .31 + t * .8) + np.sin(X * .17 - t * .53 + Y), 0, 2)[:, None] * .16 * self.light.rays
        g = np.where((Y == self.floor[X])[:, None], 1 + ca * 2.2, 1 + ca)
        bg = self.sbg * k * g
        crest = Y == self.floor[X]
        bg[crest] = bg[crest] * .55 + c.bg[Y[crest], X[crest]] * .45
        c.cells(X, Y, self.sch, self.sfg * k * g, None, bg)

    def draw_decor(self, c):
        for sp, x, y in self.decor:
            c.stamp(sp, x, y, self.light.tint, self.lay.water)

    def draw_front(self, c, t, gust):
        self.plants.draw(c, t, self.light.tint, self.lay.water, True, gust)

    def draw_glass(self, c, title=True):
        """The rims, the sides, and a little shine."""
        lay, k = self.lay, self.light.tint
        x0, x1, y0, y1 = lay.x0, lay.x1, lay.top, lay.bottom
        rim, line = np.float32(P.PANEL) * .8, np.float32(P.CYANSOFT) * (.25 + .5 * k)
        for y in () if not lay.room else (y0 - 1, y1) if y0 > 0 else (y1,):
            c.bg[y, x0 - 1 if x0 else 0:x1 + 1] = rim
            c.ch[y, x0 - 1 if x0 else 0:x1 + 1] = ord("═")
            c.fg[y, x0 - 1 if x0 else 0:x1 + 1] = line * .55
        for x in (x0 - 1, x1):
            if lay.room and 0 <= x < c.w:
                c.ch[y0:y1, x], c.fg[y0:y1, x], c.bg[y0:y1, x] = ord("║"), line * .5, rim
                for y, a in ((y0 - 1, "╔╗"), (y1, "╚╝")):
                    if y >= 0:
                        c.ch[y, x] = ord(a[x == x1])
        for x, n in ((x0 + 3, 7), (x0 + 6, 4), (x1 - 6, 5)):
            for i in range(n):
                X, Y = x + (n - i if x < (x0 + x1) / 2 else n - i), lay.surface + 3 + i
                if x0 <= X < x1 and Y < y1 and c.ch[Y, X] == 32:
                    c.ch[Y, X], c.fg[Y, X] = ord("/"), c.bg[Y, X] * .6 + np.float32(P.TEXT) * .16
