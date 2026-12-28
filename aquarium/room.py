"""Her room, around the tank: the light over it, the window with the neon behind the blinds, the list
on the wall, the desk, and Pixel in his corner."""
from __future__ import annotations

import math

import numpy as np

from . import palette as P
from . import sprites as S


class Neon:
    """The sign outside. It has never once kept time."""

    def __init__(self, rng):
        self.rng, self.level, self.until, self.steady = rng, .6, 0.0, 0.0
        self.words = "OPEN"

    def step(self, t, dt):
        self.steady = max(0, self.steady - dt)
        if self.steady:
            self.level += (1 - self.level) * min(1, dt * 6)
        elif t > self.until:
            self.level = self.rng.choice((.08, .15, .5, .75, .9, 1.0))
            self.until = t + self.rng.choice((.05, .08, .1, .3, 1.4, 3.5, 6))


class Pixel:
    """Sits, watches, naps, needs a battery."""

    def __init__(self, w):
        self.w, self.mode, self.until, self.phase, self.blink = w, "sit", 0.0, 0.0, 0.0
        self.words, self.words_until = "", 0.0
        self.away = False           # he is somewhere else in the picture

    def mrrp(self, words="MRRP", secs=2.5):
        self.words, self.words_until = words, self.w.t + secs

    def step(self, dt):
        w, r = self.w, self.w.rng
        self.phase += dt
        if w.t > self.until:
            self.mode = "nap" if r.random() < (.6 if w.light.night else .25) else "sit"
            self.until = w.t + r.uniform(30, 90)
        self.blink -= dt
        if self.blink < -r.uniform(2, 7):
            self.blink = .22
        if r.random() < dt / 90 and self.mode == "sit" and not self.away:
            self.mrrp(r.choice(("mrrp", "MRRP", "chirp", "...", "mrow?")))

    def draw(self, c, x, base, tint):
        if self.away:
            c.text(x + 1, base, "~=" * 9, P.scale(P.RED, .4))
            return
        if self.mode == "nap":
            f = S.PIXEL_NAP[int(self.phase * .7) % 2]
            for i in range(3):
                z = (self.phase * .5 + i / 3) % 1
                c.text(x + 17 + z * 5, base - 4 - z * 5, "zZz"[i], P.scale(P.GREEN, 1 - z))
        else:
            f = S.PIXEL_BLINK if self.blink > 0 else S.PIXEL_SIT[int(self.phase * .8) % 2]
            c.text(x + 1, base, "~=" * 9, P.scale(P.RED, .55))
        c.stamp(f, x, base - f.h + 1, tint)
        if self.w.t < self.words_until:
            c.text(x + 6, base - f.h - 1, self.words, P.GREEN)


class Room:
    def __init__(self, w):
        self.w, lay = w, w.lay
        self.neon, self.pixel = Neon(w.rng), Pixel(w)
        if lay.room:
            yy, xx = np.ogrid[:lay.h, :lay.w]
            dx = np.maximum(np.maximum(lay.x0 - xx, xx - lay.x1), 0)
            dy = np.maximum(np.maximum(lay.top - yy, yy - lay.bottom), 0) * 2
            self.glow = np.exp(-np.hypot(dx, dy) / 11).astype(np.float32)[..., None]
        self.scrub = 0.0            # the list: which box she has ticked, for now
        self.ticked = None
        self.fireworks: list = []

    def step(self, dt):
        self.neon.step(self.w.t, dt)
        self.pixel.step(dt)

    def draw_back(self, c):
        if not self.w.lay.room:
            # The water will write every background cell.
            c.ch.fill(32)
            return
        L = self.w.light
        c.clear(P.BG)
        c.bg += self.glow * (L.top * .55 + np.float32((2, 5, 5)))

    def draw(self, c):
        lay, L = self.w.lay, self.w.light
        self._fixture(c)
        self._stand(c)
        if lay.left >= 22:
            self._window(c, 2, max(2, lay.lid - 2), lay.left - 5, 15)
            self._desk(c, 1, lay.bottom, lay.left - 2)
        if lay.right >= 22:
            x = lay.x1 + 2
            self._list(c, x + 1, lay.lid)
            base = lay.bottom - 1
            self.pixel.draw(c, x, base, np.maximum(L.tint * .85, .5))
            c.text(x - 1, base + 1, "=" * (lay.right - 2), P.scale(P.rgb("a9744c"), .6))
            for y in range(base + 2, lay.h - 1):
                c.text(x + 1, y, "|", P.scale(P.rgb("a9744c"), .4))
                c.text(x + lay.right - 5, y, "|", P.scale(P.rgb("a9744c"), .4))

    def _fixture(self, c):
        lay, L = self.w.lay, self.w.light
        if lay.lid < 3:
            return
        k = float(max(L.tint.max(), .3))
        for a, b in lay.panes:
            a, b = max(a, lay.x0), min(b, lay.x1)
            x0, x1 = a + 8, b - 8
            if x1 - x0 < 24:
                continue
            y = lay.lid - 3
            n = x1 - x0
            c.text(x0, y, "." + "-" * (n - 2) + ".", P.scale(P.MID, .5))
            c.text(x0, y + 1, "|" + " " * (n - 2) + "|", P.scale(P.MID, .5), P.scale(P.PANEL, .7))
            name = "[ planted / 24h ramp ]"
            c.text(x0 + (n - len(name)) // 2, y + 1, name, P.scale(P.CYANSOFT, .55))
            c.text(x0 + 3, y + 1, L.clock(), P.scale(P.AMBER, .9))
            lamp = np.minimum(L.tint * np.float32((255, 250, 235)), 255)
            for i in range(1, n - 1):
                on = i % 3 != 0
                c.text(x0 + i, y + 2, "o" if on else "_", lamp if on else P.scale(P.MID, .4), tuple(lamp * .28 * k))
            for x in (x0 + 2, x1 - 3):
                for yy in range(y + 3, lay.top - 1):
                    c.text(x, yy, "|", P.scale(P.MID, .45))
        if self.w.season == "xmas":
            for i, x in enumerate(range(lay.x0 + 1, lay.x1 - 1, 5)):
                on = (int(self.w.t * 1.6) + i) % 3
                col = (P.RED, P.GREEN, P.YELLOW, P.rgb("6aa8ff"))[i % 4]
                c.text(x - 1, lay.top - 1, "-o-", P.scale(col, 1 if on else .3))

    def _stand(self, c):
        lay = self.w.lay
        wood = P.rgb("6f4a33")
        for y in range(lay.bottom + 1, lay.h):
            a, b = max(0, lay.x0 - 2), min(c.w, lay.x1 + 2)
            c.bg[y, a:b] = np.float32(wood) * (.24 - .035 * (y - lay.bottom))
            if y == lay.h - 1:
                continue
            for x in range(a, b):
                k = (x * 7 + y * 31 + (x * y) % 11) % 23
                if k in (3, 11):
                    c.ch[y, x], c.fg[y, x] = ord("-_"[k == 3]), P.scale(wood, .55)

    def _window(self, c, x, y, wide, tall):
        w, k = self.w, self.neon.level
        g = np.float32(P.rgb("38ff8a")) * k
        c.text(x, y, "." + "=" * (wide - 2) + ".", P.scale(P.MID, .45))
        for i in range(1, tall):
            Y = y + i
            c.text(x, Y, "|", P.scale(P.MID, .4))
            c.text(x + wide - 1, Y, "|", P.scale(P.MID, .4))
            if i % 2:
                # a slat, with the light along its edge
                for j in range(1, wide - 1):
                    f = .16 + .1 * math.sin(j * .5 + i)
                    c.ch[Y, x + j], c.fg[Y, x + j] = ord("="), np.float32(P.FAINT) * .8 + g * f
                    c.bg[Y, x + j] = c.bg[Y, x + j] + g * .035
            else:
                for j in range(1, wide - 1):
                    f = max(0, 1 - abs(j - wide / 2) / wide * 1.3)
                    c.bg[Y, x + j] = np.float32((1, 4, 5)) + g * .2 * f
                    rain = (j * 13 + int(w.t * 14) - i * 3) % 37 == 0
                    if rain:
                        c.ch[Y, x + j], c.fg[Y, x + j] = ord("'"), np.float32(P.BLUE) * .55
        word = self.neon.words
        if self.neon.steady:
            sx = x + (wide - len(word) * 2 + 1) // 2
            for i, ch in enumerate(word):
                c.text(sx + i * 2, y + tall // 2 - (tall // 2) % 2, ch, P.GREEN, P.scale(P.GREEN, .2))
        elif k > .4:
            sx = x + (wide - len(word) * 3 + 2) // 2
            for i, ch in enumerate(word):
                if (i + int(w.t * 3)) % 7 or k > .8:
                    c.text(sx + i * 3, y + 6, ch, tuple(g))
        for fx, fy, r, col, life in self.fireworks:
            for i in range(14):
                a = i * math.tau / 14
                X, Y = int(x + fx + math.cos(a) * r * 2), int(y + fy + math.sin(a) * r)
                if x < X < x + wide - 1 and y < Y < y + tall:
                    c.ch[Y, X], c.fg[Y, X] = ord("*" if life > .5 else "."), P.scale(col, life)
        c.text(x, y + tall, "`" + "-" * (wide - 2) + "'", P.scale(P.MID, .45))

    def _desk(self, c, x, base, wide):
        w = self.w
        n = P.rgb("a9744c")
        c.text(x, base, "=" * wide, P.scale(n, .7))
        for y in range(base + 1, w.lay.h - 1):
            c.text(x + 1, y, "|", P.scale(n, .4))
            c.text(x + wide - 3, y, "|", P.scale(n, .4))
        # books
        for i, (t, col) in enumerate((("RFC 793", P.BLUE), ("FISH 101", P.AMBER), ("Loaches", P.GREEN))):
            c.text(x + 1 + i % 2, base - 1 - i, f"[{t:<9}|", P.scale(col, .55), P.scale(col, .08))
        # coffee, always
        mx, k = x + wide - 9, 1.0
        c.text(mx, base - 3, ".----.", P.scale(P.MID, .7 * k))
        c.text(mx, base - 2, "|kaia|]", P.scale(P.MID, .7 * k), P.scale(P.MID, .08))
        c.text(mx, base - 1, "`----'", P.scale(P.MID, .7 * k))
        for i in range(4):
            u = (w.t * .35 + i / 4) % 1
            c.text(mx + 2 + math.sin(u * 7 + i) * 1.3, base - 4 - u * 5, "()~'"[i], P.scale(P.MID, .55 * (1 - u)))

    def _list(self, c, x, y):
        """The list on the wall."""
        rows = [("neon tetra", self.ticked == 0), ("kuhli loach", self.ticked == 1), ("more coffee", True)]
        k = .6
        c.text(x, y, ".---[ fish ]-----.", P.scale(P.YELLOW, k))
        for i, (t, on) in enumerate(rows):
            c.text(x, y + 1 + i, f"| [{'x' if on else ' '}] {t:<12}|", P.scale(P.YELLOW, k * (1 if on else .85)))
        c.text(x, y + 4, "`----------------'", P.scale(P.YELLOW, k))


class Machine:
    """The 486 on the sand. It saved up for, it still boots."""

    def __init__(self, w):
        self.w, self.t, self.i, self.prog = w, 0.0, 0, None
        self.next()

    PROGRAMS = {
        "boot": [(1.2, ["", "", "", ""]), (1, ["AMIBIOS (C) 1993", "", "", ""]),
                 (1.6, ["AMIBIOS (C) 1993", "80486DX2-66", "8192K OK", ""]),
                 (1.6, ["8192K OK", "WATER COOLED: YES", "", ""]), (1.4, ["Starting", "MS-DOS...", "", ""]),
                 (3, ["C:\\>_", "", "", ""])],
        "dir": [(1.5, ["C:\\TANK>dir", "", "", ""]), (3, ["C:\\TANK>dir", "PLANTS   <DIR>", "LOACH EXE   ????", "FISH  TXT      0"]),
                (2, ["PLANTS   <DIR>", "LOACH EXE   ????", "FISH  TXT      0", "C:\\TANK>_"])],
        "ask": [(2, ["C:\\>choose fish", "", "", ""]), (2, ["C:\\>choose fish", "1) neon tetra", "2) kuhli loach", "? _"]),
                (3, ["2) kuhli loach", "? 3", "", "bad command"]), (2, ["C:\\>_", "", "", ""])],
        "fish": [(2, ["Welcome to fish,", "the friendly", "interactive shell", ""]), (2, ["><>  help", "", "", ""]),
                 (2.5, ["><>  help", "blub: no manual", "entry for help", ""])],
        "login": [(1.6, ["login: _", "", "", ""]), (1.4, ["login: kaia", "Password:", "", ""]),
                  (3, ["Last login: 1994", "You have new fish", "$ _", ""])],
        "face": [(1.6, ["", "    (•‿‿•)", "", "  hi from inside"]), (.3, ["", "    (-‿‿-)", "", "  hi from inside"]),
                 (1.4, ["", "    (•‿‿•)", "", "  hi from inside"]), (1.6, ["", "    (≖‿‿≖)", "", "    ...sleepy"])],
        "safe": [(5, ["It is now safe to", "turn off", "your aquarium.", ""])],
    }

    def next(self, name=None):
        live = ("snake", "scope", "stars", "doom")
        self.prog = name or self.w.rng.choice(list(self.PROGRAMS) + ["snake", "scope", "stars"])
        self.i, self.t = 0, 0.0
        self.live = self.prog in live
        self.body = [(8, 2), (7, 2), (6, 2)]
        self.dir, self.apple, self.tick = (1, 0), (13, 1), 0.0

    def step(self, dt):
        self.t += dt
        if self.live:
            if self.prog == "snake":
                self._snake(dt)
            if self.t > 16:
                self.next()
        elif self.t > self.PROGRAMS[self.prog][self.i][0]:
            self.t, self.i = 0.0, self.i + 1
            if self.i >= len(self.PROGRAMS[self.prog]):
                self.next()

    def _snake(self, dt):
        self.tick += dt
        if self.tick < .16:
            return
        self.tick = 0
        (x, y), (ax, ay) = self.body[0], self.apple
        opts = sorted(((1, 0), (-1, 0), (0, 1), (0, -1)), key=lambda d: abs(x + d[0] - ax) + abs(y + d[1] - ay))
        for d in opts:
            n = (x + d[0], y + d[1])
            if 0 <= n[0] < 17 and 0 <= n[1] < 4 and n not in self.body:
                self.body.insert(0, n)
                if n == self.apple:
                    self.apple = (self.w.rng.randrange(17), self.w.rng.randrange(4))
                else:
                    self.body.pop()
                return
        self.next("snake") if self.t < 12 else self.next()

    def lines(self):
        t, p = self.t, self.prog
        if p == "snake":
            g = [[" "] * 17 for _ in range(4)]
            g[self.apple[1]][self.apple[0]] = "*"
            for i, (x, y) in enumerate(self.body):
                g[y][x] = "o" if i else "@"
            return ["".join(r) for r in g]
        if p == "scope":
            out = [[" "] * 17 for _ in range(4)]
            for x in range(17):
                y = 1.5 + 1.6 * math.sin(x * .7 + t * 5) * math.sin(t * .7 + x * .1)
                out[int(min(3, max(0, round(y))))][x] = "~"
            return ["".join(r) for r in out]
        if p == "stars":
            out = [[" "] * 17 for _ in range(4)]
            for i in range(14):
                z = 1 - ((t * .35 + i * .137) % 1)
                x, y = 8 + math.cos(i * 2.4) * 2 / (z + .1), 1.7 + math.sin(i * 2.4) * .6 / (z + .1)
                if 0 <= x < 17 and 0 <= y < 4:
                    out[int(y)][int(x)] = "*" if z < .3 else "." if z > .6 else "+"
            return ["".join(r) for r in out]
        if p == "doom":
            s = int(t * 3) % 3
            return ["\\_    " + "  _  ".center(5) + "    _/", "| |__ " + ("(@_@)" if t % 4 < 2.6 else "*POW*") + " __| |",
                    "|_|  /" + "#" * (3 + s % 2) + "\\   |_|", f"/HP {100 - int(t) * 3:3d}%  AMMO 50"[:17]]
        return self.PROGRAMS[p][min(self.i, len(self.PROGRAMS[p]) - 1)][1]

    def draw(self, c, x, y):
        w = self.w
        flick = .85 + .15 * math.sin(w.t * 23) * (w.rng.random() < .3)
        for i, l in enumerate(self.lines()):
            if l.endswith("_") and w.t % 1 > .5:
                l = l[:-1]
            c.text(x + 4, y + 2 + i, f"{l:<17}"[:17], P.scale(P.GREEN, .9 * flick), P.scale(P.GREEN, .075 + .03 * flick), clip=w.lay.water)
