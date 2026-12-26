"""What turns up when nobody is looking. Each one is a generator: it runs a frame at a time until it is
over. The director picks the next; the logbook remembers which have been seen."""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np

from . import palette as P
from . import sprites as S
from .fishes import KOI, PHASES, gourami, koi
from .life import Shrimp
from . import voice

EGGS: dict[str, "Egg"] = {}


class Egg:
    def __init__(self, id, title, hint, run, weight=2.0, stage=False, when=None, dry=False, on=None):
        self.id, self.title, self.hint, self.run = id, title, hint, run
        self.weight, self.stage, self.when, self.dry, self.on = weight, stage, when, dry, on


def egg(id, title, hint, **k):
    """`stage`: it needs the tank to itself. `when(w)`: whether it can happen now. `dry`: it happens in an
    empty tank as well. `on(now)`: the moment it is for, when it goes to the front."""
    def add(f):
        EGGS[id] = Egg(id, title, hint, f, **k)
        return f
    return add


class Logbook:
    """Which have been seen, and how often. Kept between nights."""

    def __init__(self, path: Path | None = None):
        self.path, self.seen, self.nights = path, {}, 0
        self._read()

    def _read(self):
        path = self.path
        if path and path.exists():
            try:
                d = json.loads(path.read_text())
                self.seen, self.nights = {str(k): int(v) for k, v in d["seen"].items()}, int(d.get("nights", 0))
            except (ValueError, KeyError, TypeError, AttributeError):
                path.replace(path.with_suffix(".unreadable"))      # kept to look at, not written over

    @contextlib.contextmanager
    def _writing(self):
        """Read, change and write as one step: a second tank may be open."""
        if not self.path:
            yield
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._read()
            yield
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"nights": self.nights, "seen": self.seen}, indent=1))
            os.replace(tmp, self.path)

    def night(self):
        with self._writing():
            self.nights += 1

    def add(self, id) -> bool:
        """True the first time."""
        with self._writing():
            new = id not in self.seen
            self.seen[id] = self.seen.get(id, 0) + 1
        return new


class Director:
    def __init__(self, w, book: Logbook | None = None):
        self.w, self.book = w, book or Logbook()
        self.running: list = []                 # (egg, generator)
        self.next_at = 14.0 + w.rng.uniform(0, 10)
        self.recent: list[str] = []
        self.pace, self.chest_open = 1.0, False
        self.done_at: dict[str, str] = {}
        self.gap = (18, 46)
        self.feed_at = 50.0

    @property
    def total(self):
        return len(EGGS)

    @property
    def found(self):
        return sum(k in EGGS for k in self.book.seen)

    def on_stage(self):
        return any(e.stage for e, _ in self.running)

    def can(self, e: Egg) -> bool:
        w = self.w
        return (w.stocked or e.dry) and e.on is None and not (e.stage and self.on_stage()) and (e.when is None or bool(e.when(w)))

    def start(self, id: str) -> bool:
        e = EGGS.get(id)
        if not e or any(r[0] is e for r in self.running):
            return False
        self.running.append((e, e.run(self.w)))
        self.recent = (self.recent + [id])[-16:]
        if self.book.add(id) and self.w.t > 1:
            w = self.w
            w.say(f"logbook, {self.found} of {self.total}: {e.title.lower()}.", 6)
        return True

    def step(self, dt):
        w = self.w
        for r in list(self.running):
            try:
                next(r[1])
            except StopIteration:
                self.running.remove(r)
        n = w.now()
        stamp = f"{n.tm_yday}:{n.tm_hour}:{n.tm_min}"
        for e in EGGS.values():                         # the ones that keep an appointment
            if e.on and e.on(n) and self.done_at.get(e.id) != stamp and (w.stocked or e.dry) and (e.when is None or e.when(w)):
                if not (e.stage and self.on_stage()):
                    self.done_at[e.id] = stamp
                    self.start(e.id)
        if w.stocked and w.t > self.feed_at and not self.on_stage():
            self.feed_at = w.t + w.rng.uniform(200, 380)
            self.start("feeding")
        if w.t > self.next_at and len(self.running) < 2:
            self.next_at = w.t + w.rng.uniform(*self.gap)
            self.surprise()

    def surprise(self):
        ready = [e for e in EGGS.values() if self.can(e) and e.id not in self.recent and not any(r[0] is e for r in self.running)]
        if ready:
            k = [e.weight * (2.5 if e.id not in self.book.seen else 1) for e in ready]
            self.start(self.w.rng.choices(ready, k)[0].id)


# ---------------------------------------------------------------- helpers

def wait(w, secs):
    end = w.t + secs
    while w.t < end:
        yield


def until_gone(*actors):
    while any(a.alive for a in actors):
        yield


def trail(w, a, rate=1.6, dx=0.0, dy=0.0):
    if w.rng.random() < w.dt * rate:
        w.bubble(a.x + (a.width if a.face > 0 else 0) + dx, a.y + dy)


def big(w):
    return w.big


def deep(w):
    return w.lay.bottom - w.lay.surface >= 16 and w.tank_width() >= 60


def middle(w):
    """The middle of a monitor, inside the glass."""
    a, b = w.rng.choice(w.lay.panes)
    return (max(a, w.lay.x0) + min(b, w.lay.x1)) // 2


FONT = {"K": "#..# #.#. ##.. #.#. #..#", "A": ".##. #..# #### #..# #..#", "I": "# # # # #", "H": "#.# #.# ### #.# #.#",
        "0": "### #.# #.# #.# ###", "1": ".# ## .# .# .#", "2": "### ..# ### #.. ###", "3": "### ..# ### ..# ###",
        "4": "#.# #.# ### ..# ..#", "5": "### #.. ### ..# ###", "6": "### #.. ### #.# ###", "7": "### ..# ..# .#. .#.",
        "8": "### #.# ### #.# ###", "9": "### #.# ### ..# ###", ":": ". # . # .", " ": ". . . . ."}
HEART = ".##.##. ####### ####### .#####. ..###.. ...#..."
INVADER = "..#.....#.. ...#...#... ..#######.. .##.###.##. ########### #.#######.# #.#.....#.# ...##.##..."
BIGFISH = "....###..... #..######... ##.#######.. ##########.# ###########. ##.#######.. #..######... ....###....."


def seats(shape: list[str], cx, cy, px=7, py=2):
    n, wide = len(shape), max(map(len, shape))
    return np.array([(cx + (x - (wide - 1) / 2) * px, cy + (y - (n - 1) / 2) * py)
                     for y, r in enumerate(shape) for x, ch in enumerate(r) if ch == "#"], float)


def spelled(text):
    rows = [""] * 5
    for ch in text:
        g = FONT[ch].split()
        rows = [r + ("." if r else "") + g[i] for i, r in enumerate(rows)]
    return rows


def formation(w, shape, secs=9.0, py=2, move=None, px=None):
    """The shoal takes its places, holds them, and lets go."""
    s = w.neons
    wide = max(map(len, shape))
    px = px or min(7, max(6, (w.tank_width() - 10) // wide))
    a, b = w.lay.pane_of(s.p[:, 0].mean())
    cx = (max(a, w.lay.x0) + min(b, w.lay.x1)) / 2
    cy = w.lay.surface + (w.lay.bottom - w.lay.sand - w.lay.surface) * .42
    base = seats(shape, cx, cy, px, py)
    order = np.argsort(s.p[:, 0])                          # whoever is nearest that side sits on that side
    s.p, s.v, s.phase, s.face = s.p[order], s.v[order], s.phase[order], s.face[order]
    base = base[np.argsort(base[:, 0], kind="stable")]
    t0 = w.t
    try:
        while w.t - t0 < secs + 5:
            u = max(0, w.t - t0 - 5)
            s.seats = base + (move(u) if move else (0, 0))
            w.others = max(.16, 1 - .4 * max(0, w.t - t0 - 1.5)) if w.t - t0 < secs + 3 else min(1, w.others + w.dt * .6)
            yield
    finally:
        s.seats, w.others = None, 1.0
    s.until = 0


def ebb(w, rows=4):
    """A full tank has no waterline to float on: let some out. Gives the row it is at."""
    T = w.tank
    if w.lay.room:
        return w.lay.surface
    while T.level < rows:
        T.level = min(rows, T.level + w.dt * 3)
        yield
    return w.lay.surface + rows


def refill(w):
    while w.tank.level > 0:
        w.tank.level = max(0.0, w.tank.level - w.dt * 3)
        yield


def can_form(shape_n):
    return lambda w: w.big and w.neons is not None and len(w.neons) >= shape_n and w.neons.seats is None


# ---------------------------------------------------------------- feeding, and the calendar

@egg("feeding", "Dinner", "it falls from the sky", when=lambda w: False)
def feeding(w):
    x = middle(w) + w.rng.randint(-25, 25)
    lay = w.lay
    if w.big:
        a = w.add(S.HAND, x - 6, lay.top - 7, vy=6, clip=lay.glass, glow=1)
        a.leaves = False
        yield from wait(w, 1.0)
        a.vy = 0
        for _ in range(3):
            w.feed(x + 4, 6)
            a.x += 1
            yield from wait(w, .3)
            a.x -= 1
            yield from wait(w, .3)
        a.vy = -6
        a.life = a.t + 1.4
    else:
        w.feed(x)
        yield


@egg("clock", "Punctual tetras", "on the hour, look up", stage=True, when=can_form(40), on=lambda n: n.tm_min == 0)
def clock(w):
    n = w.now()
    yield from formation(w, spelled(f"{n.tm_hour}:00"), 14)


@egg("leet", "The old spelling", "a time only some people notice", stage=True, when=can_form(34), on=lambda n: (n.tm_hour, n.tm_min) == (13, 37))
def leet(w):
    w.say("they learned that on a bbs.")
    yield from formation(w, spelled("1337"), 14)


@egg("404", "Not found", "a time that is also an error", stage=True, when=lambda w: w.stocked, on=lambda n: n.tm_hour == 4 and n.tm_min == 4)
def not_found(w):
    x = middle(w)
    w.burst(x, w.lay.bottom - 8, 40, 30)
    yield from wait(w, .6)
    w.hidden = True
    try:
        p = w.pop(x - 12, w.lay.surface + (w.lay.bottom - w.lay.surface) // 2 - 3, ["404", "fish not found"], 50, P.AMBER)
        w.say("it's 4:04. they think they're funny.")
        yield from wait(w, 45)
        p[3] = 0
    finally:
        w.hidden = False
    w.burst(x, w.lay.bottom - 8, 40, 30)


@egg("wish", "11:11", "make one", on=lambda n: n.tm_hour in (11, 23) and n.tm_min == 11, dry=True)
def wish(w):
    x = middle(w)
    w.say("11:11. go on, then.")
    for i in range(24):
        w.bubs.letter(x + w.rng.randint(-14, 14), w.lay.bottom - w.lay.sand - 1, w.rng.choice("*+.*"), w.rng.choice((P.YELLOW, P.CYAN, P.WHITE)), 5)
        yield from wait(w, .25)


@egg("xmas", "Hats", "a season for them", on=lambda n: n.tm_mon == 12 and n.tm_mday >= 12 and n.tm_mday < 31 and n.tm_min % 20 == 7, dry=True)
def xmas(w):
    w.say(w.rng.choice(("they didn't ask for the hats.", "lights on the rim. pixel is going to have those off by morning.", "it's snowing in there. don't look into it.")))
    flakes = [[w.rng.uniform(w.lay.x0, w.lay.x1), w.rng.uniform(w.lay.surface - 30, w.lay.surface), w.rng.uniform(1.5, 3.5)] for _ in range(max(12, w.lay.w // 5))]

    def snow(c):
        for f in flakes:
            f[1] += f[2] * w.dt
            f[0] += math.sin(w.t + f[2] * 9) * w.dt * 1.5
            c.text(f[0], f[1], "*" if f[2] > 2.6 else ".", P.scale(P.WHITE, .75), clip=w.lay.water)
    w.overlays.append(snow)
    yield from wait(w, 32)
    w.overlays.remove(snow)


@egg("newyear", "Outside, for once", "once a year", on=lambda n: ((n.tm_mon, n.tm_mday) in ((12, 31), (1, 1)) and n.tm_min % 10 == 0), dry=True)
def newyear(w):
    r, room = w.rng, w.room
    n = w.now()
    if not w.lay.room:                                     # no window to see it through: they do it themselves
        year = str(n.tm_year + (n.tm_mon == 12))
        show = formation(w, spelled(year), 24) if can_form(34)(w) else wait(w, 24)
        for _ in show:
            if r.random() < w.dt * 1.2:
                w.burst(r.uniform(w.lay.x0 + 8, w.lay.x1 - 8), r.uniform(w.lay.surface + 6, w.lay.bottom - w.lay.sand - 4), 26, 5)
                w.light.flash += np.float32(r.choice((P.GREEN, P.AMBER, P.CYAN, P.YELLOW))) * .2
            yield
        return
    if (n.tm_mon, n.tm_mday, n.tm_hour, n.tm_min) == (1, 1, 0, 0):
        w.say("happy new year. still no fish.", 20)
    end = w.t + 45
    while w.t < end:
        if r.random() < w.dt * 1.4:
            col = r.choice((P.GREEN, P.AMBER, P.CYAN, P.rgb("ff7ac0"), P.YELLOW))
            room.fireworks.append([r.uniform(4, 18), r.uniform(3, 11), 0.0, col, 1.0])
            w.light.flash += np.float32(col) * .25
        for f in room.fireworks:
            f[2] += w.dt * 4
            f[4] -= w.dt * .7
        room.fireworks = [f for f in room.fireworks if f[4] > 0]
        yield
    room.fireworks = []


@egg("fools", "Reverse gear", "the first day of one month", on=lambda n: (n.tm_mon, n.tm_mday) == (4, 1) and n.tm_min % 15 == 1)
def fools(w):
    w.say("they've been like this all day.")
    yield


# ---------------------------------------------------------------- they can spell

@egg("signature", "Signed", "the shoal knows one word", stage=True, weight=3, when=can_form(39))
def signature(w):
    w.say("i didn't teach them that.")
    yield from formation(w, spelled("KAIA"), 11)


@egg("heart", "Sentimental", "don't make it weird", stage=True, weight=2, when=can_form(30))
def heart(w):
    yield from formation(w, HEART.split(), 8)
    w.say("we're not going to talk about it.")


@egg("invader", "Wave one", "left, right, down a row", stage=True, weight=2, when=can_form(44))
def invader(w):
    yield from formation(w, INVADER.split(), 13, 2, lambda u: ((int(u * 1.5) % 8 - 4) * 2 if int(u * 1.5) // 8 % 2 == 0 else (4 - int(u * 1.5) % 8) * 2, int(u * 1.5) // 8))


@egg("bigfish", "Always a bigger fish", "it's made of the small ones", stage=True, weight=2, when=can_form(44))
def bigfish(w):
    a, b = w.lay.x0, w.lay.x1
    w.say("strength in numbers. unix philosophy, basically.")
    for f in w.fish:
        if f.name == "puffer":
            w.scare(f.x, f.y, 30, 4, 6)
    yield from formation(w, BIGFISH.split(), 11, 2, lambda u: (min(40, u * 6) * (1 if w.neons.p[:, 0].mean() < (a + b) / 2 + 60 else 1), math.sin(u) * 1.2), 6)


# ---------------------------------------------------------------- Pixel

@egg("rounds", "Rounds", "somebody's checking the perimeter", weight=3, dry=True, when=lambda w: w.lay.room and w.lay.w >= 100 and w.lay.h >= 34 and not w.room.pixel.away)
def rounds(w):
    px, lay = w.room.pixel, w.lay
    px.away = True
    try:
        f = S.PIXEL_WALK[0]
        a = w.add(S.PIXEL_WALK, lay.w + 1, lay.h - 1 - f.h, vx=-9, z="room", fps=3.4, clip=(0, 0, lay.w, lay.h))
        a.leaves, a.lit = False, (.75, .75, .75)
        stop = w.rng.uniform(.3, .7) * lay.w
        stopped = False
        while a.x > -f.w - 2:
            if a.x < stop and not stopped:
                stopped, a.vx, a.fps = True, 0, 0
                w.pop(a.x + 2, a.y - 5, w.rng.choice(("MRRP.", "MRRP?", "mrow.", "*chirp*")), 2.5, P.GREEN)
                yield from wait(w, 3)
                a.vx, a.fps = -9, 3.4
            yield
        a.alive = False
        yield from wait(w, 12)
    finally:
        px.away = False
    px.mrrp("mrrp.")


@egg("cursor", "Unfinished business", "he has never caught it", weight=3, dry=True, when=lambda w: w.lay.room and w.lay.w >= 100 and w.lay.h >= 34 and not w.room.pixel.away)
def cursor(w):
    px, lay = w.room.pixel, w.lay
    px.away = True
    arrow = S.Sprite("|\\\n|_\\\n  \\", "ee\neee\n  e", filled=False)
    try:
        f = S.PIXEL_WALK[0]
        way = w.rng.choice((-1, 1))
        x0 = -30 if way > 0 else lay.w + 30
        m = w.add(arrow, x0 + way * 28, lay.h - 6, vx=way * 26, z="room", clip=(0, 0, lay.w, lay.h))
        a = w.add(S.PIXEL_WALK, x0, lay.h - 1 - f.h, vx=way * 26, z="room", fps=9, clip=(0, 0, lay.w, lay.h))
        m.leaves = a.leaves = False
        a.lit = (.8, .8, .8)
        while -40 <= a.x <= lay.w + 40:
            gap = (m.x - a.x) * way
            m.y = lay.h - 6 - abs(math.sin(w.t * 4)) * 3
            a.vx = way * (30 if gap > 34 else 22)
            yield
        a.alive = m.alive = False
        yield from wait(w, 6)
        w.say("pixel 0, mouse cursor 1,044.")
    finally:
        px.away = False


@egg("paw", "A paw", "from above", weight=3, dry=True, stage=True, when=lambda w: w.lay.h >= 34 and not w.room.pixel.away)
def paw(w):
    px, lay = w.room.pixel, w.lay
    px.away = True
    try:
        x = middle(w) + w.rng.randint(-30, 30)
        a = w.add(S.PAW, x, lay.top - 5, z="front", clip=lay.glass)
        a.leaves, a.lit = False, (.9, .9, .9)
        up = w.add(S.PIXEL_NAP[0], x - 6, max(0, lay.top - 6), z="room", clip=(0, 0, lay.w, max(0, lay.top - 1)))
        up.leaves, up.lit = False, (.8, .8, .8)
        for swat in range(3):
            for k in range(5):
                a.y += 1
                yield from wait(w, .09)
            w.scare(x + 4, a.y + 4, 34, 7, .6)
            w.burst(x + 4, a.y + 5, 8)
            w.gust += w.rng.choice((-1, 1)) * 1.2
            yield from wait(w, .5)
            for k in range(5):
                a.y -= 1
                yield from wait(w, .07)
            yield from wait(w, w.rng.uniform(.6, 1.6))
        a.alive = up.alive = False
        w.say(w.rng.choice(("pixel. no.", "pixel, that's not a touchscreen.", "he's not waterproof. he knows he's not waterproof.")))
    finally:
        px.away = False


@egg("eyes", "Being watched", "two lights in the dark", weight=2.5, dry=True, stage=True, when=lambda w: w.big and not w.room.pixel.away)
def eyes(w):
    px, lay = w.room.pixel, w.lay
    px.away = True
    cx, base = middle(w) + w.rng.randint(-20, 20), lay.bottom
    s = {"up": 0.0, "blink": 0.0, "wide": 0.0}

    def face(c):
        up = s["up"]
        top = base - 15 * up
        for y in range(int(top) - 6, base):
            v = (y - top) / 15
            if v < 0:                                                      # ears
                spans = [(cx - 22 + (-v) * 6, cx - 11 - (-v) * 9), (cx + 11 + (-v) * 9, cx + 22 - (-v) * 6)]
            else:
                r = 22 + 3 * math.sin(min(1, v) * math.pi / 2)
                spans = [(cx - r, cx + r)]
            for a, b in spans:
                a, b = int(max(a, lay.x0)), int(min(b, lay.x1))
                if b > a and lay.surface < y < base:
                    c.ch[y, a:b] = 32
                    c.bg[y, a:b] = c.bg[y, a:b] * .12 + np.float32((3, 6, 6))
                    c.text(a, y, "/" if v < .2 else "|", P.scale(P.FAINT, 1.1), clip=lay.water)
                    c.text(b - 1, y, "\\" if v < .2 else "|", P.scale(P.FAINT, 1.1), clip=lay.water)
        fish = min(w.fish, key=lambda f: abs(f.x - cx), default=None)
        look = max(-2, min(2, ((fish.x if fish else cx) - cx) / 14))
        for side in (-1, 1):
            ex, ey = cx + side * 10, top + 6
            shut = s["blink"] > 0
            rows = ["  .---.  ", " /     \\ ", "(       )", " \\     / ", "  `---'  "] if not shut else ["", "", " `-...-' ", "", ""]
            for i, r in enumerate(rows):
                c.text(ex - 4, ey - 2 + i, r, P.GREEN, clip=lay.water)
                if not shut and 0 < i < 4:
                    c.text(ex - 3 + (i != 2), ey - 2 + i, " " * (5 if i != 2 else 7), P.GREEN, P.scale(P.GREEN, .3), clip=lay.water)
                    p = "(@)" if s["wide"] else " | "
                    c.text(ex + look - 1, ey - 2 + i, p, P.WHITE if s["wide"] else P.BG, P.scale(P.GREEN, .55), clip=lay.water)
        c.text(cx - 1, top + 10, "\\_/", P.scale(P.AMBER, .8), clip=lay.water)
        for side in (-1, 1):
            for k in (-1, 0, 1):
                c.text(cx + side * 14 - 3, top + 10 + k, "------", P.scale(P.MID, .3), clip=lay.water)
    w.overlays.append(face)
    try:
        while s["up"] < 1:
            s["up"] = min(1, s["up"] + w.dt * .3)
            yield
        for _ in range(3):
            yield from wait(w, w.rng.uniform(1.5, 3))
            s["blink"] = 1
            yield from wait(w, .2)
            s["blink"] = 0
        s["wide"] = 1
        yield from wait(w, .8)
        w.tap(cx, base - 10)
        w.scare(cx, base - 10, 60, 7, 1)
        yield from wait(w, .5)
        s["wide"] = 0
        while s["up"] > 0:
            s["up"] -= w.dt * .8
            yield
    finally:
        w.overlays.remove(face)
        px.away = False


@egg("battery", "Low battery", "chirp", dry=True, when=lambda w: w.lay.right >= 22 and not w.room.pixel.away)
def battery(w):
    px = w.room.pixel
    px.mode, px.until = "sit", w.t + 20
    for _ in range(3):
        px.mrrp("chirp [#..]", 1.2)
        yield from wait(w, 3)
    w.say("pixel wants a battery. pixel can have a battery.")
    yield from wait(w, 4)
    px.mrrp("[###] MRRP", 3)


# ---------------------------------------------------------------- her

@egg("decision", "Decided", "for about ten seconds", dry=True, when=lambda w: w.lay.right >= 22)
def decision(w):
    room = w.room
    pick = w.rng.randrange(2)
    w.say("okay. deciding. for real this time.", 5)
    yield from wait(w, 5)
    room.ticked = pick
    w.say(("neon tetras." if pick == 0 else "kuhli loaches.") + " done. that's the one.", 6)
    yield from wait(w, 11)
    room.ticked = None
    w.say("...i'm going to sleep on it.", 6)
    yield


@egg("sign", "The sign holds", "outside, through the blinds", dry=True, when=lambda w: w.lay.left >= 22)
def sign(w):
    n = w.room.neon
    n.words, n.steady = w.rng.choice(("HI EKCO", "KAIA", "GO TO BED", "><((°>", "STAY")), 7.0
    w.say("...did the sign just")
    yield from wait(w, 7.2)
    n.words = "OPEN"


@egg("algae", "Pea soup", "november, again", stage=True, dry=True, weight=1.4, when=deep)
def algae(w):
    T, lay = w.tank, w.lay
    try:
        while T.algae < .95:
            T.algae = min(.95, T.algae + w.dt / 16)
            yield
        w.say("green again. okay. thirty percent, and six hours of light.")
        yield from wait(w, 6)
        x = middle(w) + 20
        drop = (lay.bottom - lay.surface) * .3
        hose = S.Sprite("\n".join(["|:|"] * int(drop + 6) + ["(_)"]), "\n".join(["ccc"] * int(drop + 7)))
        a = w.add(hose, x, lay.top, z="front", clip=lay.glass)
        a.leaves = False
        while T.level < drop:
            T.level = min(drop, T.level + w.dt * drop / 9)
            yield
        yield from wait(w, 2)
        while T.level > 0:
            T.level = max(0, T.level - w.dt * drop / 8)
            T.algae = max(0, T.algae - w.dt / 9)
            if w.rng.random() < w.dt * 20:
                w.bubble(x + 1 + w.rng.gauss(0, 2), lay.surface + T.level + w.rng.uniform(2, 9))
            yield
        a.alive = False
        while T.algae > 0:
            T.algae = max(0, T.algae - w.dt / 9)
            yield
        w.say("clear. starkind called it.")
    finally:
        T.level = T.algae = 0.0


@egg("flower", "It flowered", "anubias, when it feels like it", dry=True, when=lambda w: hasattr(w.tank, "flower"))
def flower(w):
    x, y = w.tank.flower
    bud = S.Sprite("  _\n (_`.\n  \\ )\n  |'\n  |", "  e\n eewe\n  w Y\n  g\n  g", filled=False)
    a = w.add(bud, x, y - 2, z="front")
    a.leaves = False
    a.life = 80
    w.say("the anubias flowered. under water. nobody asked it to.")
    yield from until_gone(a)


# ---------------------------------------------------------------- passing through

@egg("tux", "The penguin", "he's not supposed to be this far down", weight=3, when=deep)
def tux(w):
    a = w.cross(S.TUX, 9, w.rng.uniform(.2, .6), fps=4)
    said = False
    while a.alive:
        trail(w, a, 3)
        if not said and a.t > 5:
            said = True
            w.pop(lambda: (a.x + 8, a.y - 4), None, w.rng.choice((["btw"], ["$ sudo swim"], ["free as in", "freediving"])), 4, P.YELLOW)
        yield


@egg("astra", "ASTRA-1", "one ping only", weight=2.5, when=lambda w: w.big)
def astra(w):
    a = w.cross(S.SUB, 6, w.rng.uniform(.25, .55), fps=5)
    pings, last = [], 0.0

    def sonar(c):
        for p in pings:
            r = (w.t - p[2]) * 18
            k = max(0, 1 - r / 42)
            for i in range(-6, 7):
                an = i * .13 + (0 if p[3] > 0 else math.pi)
                c.text(p[0] + math.cos(an) * r, p[1] + math.sin(an) * r / 2, ")" if p[3] > 0 else "(", P.scale(P.GREEN, .8 * k), clip=w.lay.water)
    w.overlays.append(sonar)
    try:
        while a.alive:
            trail(w, a, 4, -a.width * a.face, 4)
            if w.t - last > 4.5:
                last = w.t
                pings = [p for p in pings if w.t - p[2] < 3] + [(a.x + (a.width if a.face > 0 else 0), a.y + 5, w.t, a.face)]
            yield
    finally:
        w.overlays.remove(sonar)


@egg("jellies", "Moon jellies", "they only come up at night", weight=4, when=lambda w: w.light.night and deep(w))
def jellies(w):
    cx, out = middle(w), []
    for i in range(6 if w.big else 3):
        a = w.add(S.JELLY, cx + w.rng.randint(-40, 40), w.lay.bottom - 3, vy=-w.rng.uniform(1.5, 2.6), z=w.rng.choice(("back", "mid")), fps=1.2, bob=.5)
        a.life = 24
        out.append(a)
        yield from wait(w, 1.8)
    yield from until_gone(*out)


@egg("whale", "Something large", "behind everything", stage=True, weight=2, when=big)
def whale(w):
    lay = w.lay
    way = w.rng.choice((-1, 1))
    s = {"x": lay.x0 - 70 if way > 0 else lay.x1 + 70}
    cy = lay.surface + (lay.bottom - lay.surface) * .45
    yy, xx = np.mgrid[lay.surface + 1:lay.bottom, lay.x0:lay.x1].astype(np.float32)

    def shade(c):
        u = (xx - s["x"]) * way
        v = (yy - cy) * 2 - np.sin(w.t * .8 + u * .04) * 2
        fat = 17 * np.sqrt(np.clip(1 - ((u - 8) / 52) ** 2, 0, 1)) * np.where(u < 0, 1 + u / 75, 1)
        body = np.abs(v) < fat
        flap = np.sin(w.t * 1.1) * 7
        tail = (u < -36) & (u > -66) & (np.abs(v - flap * (-36 - u) / 30) < 1.5 + (-36 - u) * .42) & (np.abs(v - flap * (-36 - u) / 30) > np.clip(-54 - u, 0, None) * .9)
        fin = (u > 4) & (u < 22) & (v > 8) & (v < 27) & (np.abs(u - 20 + (v - 8) * .8) < 5)
        m = body | tail | fin
        c.bg[lay.surface + 1:lay.bottom, lay.x0:lay.x1][m] *= .58
        ex, ey = s["x"] + way * 44, cy + 1
        if w.t % 7 > .3:
            c.text(ex - 1, ey, "(°)", P.scale(P.CYANSOFT, .5), clip=lay.water)
    w.shadows.append(shade)
    try:
        said = False
        while lay.x0 - 75 < s["x"] < lay.x1 + 75:
            s["x"] += way * 9 * w.dt
            if not said and (lay.x0 < s["x"] < lay.x1):
                said = True
                w.say("...that's a twenty gallon tank.")
            yield
    finally:
        w.shadows.remove(shade)


@egg("skeleton", "Legacy fish", "still in production", weight=1.6, when=deep)
def skeleton(w):
    a = w.cross(S.SKELETON, 8, w.rng.uniform(.3, .8), fps=4)
    w.say("don't touch that one. nobody knows what depends on it.")
    yield from until_gone(a)


@egg("bones", "The dead shift", "the last week of one month", on=lambda n: n.tm_mon == 10 and n.tm_mday >= 24 and n.tm_min % 12 == 3)
def bones(w):
    out = []
    for i in range(5):
        out.append(w.cross(S.SKELETON, 7, .15 + i * .17, way=1, fps=4))
        yield from wait(w, 1.3)
    w.say("they only do this in october.")
    yield from until_gone(*out)


@egg("segfault", "Segmentation fault", "it read where it shouldn't", weight=3, when=deep)
def segfault(w):
    a = w.cross(S.GLITCH, 9, w.rng.uniform(.25, .7), fps=8)
    stop = w.t + w.rng.uniform(4, 9)
    while w.t < stop and a.alive:
        if w.rng.random() < w.dt * 2:
            a.x += w.rng.choice((-3, 3))
        yield
    if not a.alive:
        return
    a.vx, a.fps = 0, 0
    w.pop(a.x - 6, a.y - 5, ["Segmentation fault", "(core dumped)"], 5, P.RED)
    yield from wait(w, 1.6)
    a.alive = False
    f = a.frames[0]
    for x, y in zip(f.dx.tolist(), f.dy.tolist()):
        if w.rng.random() < .8:
            w.bubs.letter(a.x + x, a.y + y, w.rng.choice("0123456789abcdef"), P.GREEN, w.rng.uniform(1.5, 7))
    yield from wait(w, 3)


@egg("handshake", "Three-way handshake", "they're very polite", weight=3, when=deep)
def handshake(w):
    y = .35 + w.rng.random() * .3
    lay = w.lay
    row = lay.surface + (lay.bottom - lay.surface) * y
    mid = middle(w)
    a0, b0 = max(lay.x0 + 2, mid - 60), min(lay.x1 - 14, mid + 50)
    for text, way in (("[SYN]>", 1), ("<[SYN,ACK]", -1), ("[ACK]>", 1), ("[GET /snacks]>", 1), ("<[200 OK]", -1)):
        s = S.Sprite("><>" + text if way > 0 else text[1:] + "<><", "ccc" + "Y" * len(text) if way > 0 else "Y" * (len(text) - 1) + "ccc", filled=False)
        a = w.add(s, a0 if way > 0 else b0, row, vx=way * 24)
        a.face = 1
        while a.alive and (a.x < b0 if way > 0 else a.x > a0):
            yield
        a.alive = False
        w.burst(a.x, row, 3, 1)
        if text.startswith("<[200"):
            w.feed(a0 + 6, 6)
    yield


@egg("pacman", "Waka", "it was only a matter of time", weight=2.5, when=deep)
def pacman(w):
    pac = [S.Sprite(" .--.\n/ o .'\n\\   `.\n `--'", " YYYY\nY e YY\nY   YY\n YYYY"), S.Sprite(" .--.\n/ o  \\\n\\  --<\n `--'", " YYYY\nY e  Y\nY  YYY\n YYYY")]
    ghost = [S.Sprite(" .-.\n/o o\\\n|   |\n^v^v^", " kkk\nke ek\nk   k\nkkkkk", keys={"k": (c, .3, True)}) for c in (P.RED, P.rgb("ff7ac0"), P.CYAN, P.ORANGE)]
    way, y = 1, w.rng.uniform(.25, .7)
    a = w.cross(pac, 13, y, way=way, fps=6, bob=0)
    dots = [a.x + i * 6 for i in range(3, (w.lay.x1 - w.lay.x0) // 6)]

    def pellets(c):
        for d in dots:
            if d > a.x + 5:
                c.text(d, a.y + 2, "·", P.YELLOW, clip=w.lay.water)
    w.overlays.append(pellets)
    gs = []
    try:
        while a.alive or any(g.alive for g in gs):
            if len(gs) < 4 and a.t > 2.4 + len(gs) * .7:
                g = w.cross([ghost[len(gs)]], 13, y, way=way, bob=.4)
                gs.append(g)
            yield
    finally:
        w.overlays.remove(pellets)


@egg("abduction", "Abduction", "they only wanted one", stage=True, weight=2.5, when=lambda w: w.big and w.snails)
def abduction(w):
    lay, s = w.lay, w.rng.choice(w.snails)
    u = w.add(S.UFO, lay.x0 - 20, lay.surface + 3, vx=26, bob=.7, fps=1)
    u.leaves = False
    while u.x < s.x - 8:
        yield
    u.vx, u.x = 0, s.x - 8
    beam = {"on": True}
    x = s.x

    def ray(c):
        if beam["on"]:
            for y in range(int(u.y) + 5, int(s.y) + 2):
                r = 2 + (y - u.y) * .22
                for X in range(int(x - r), int(x + r) + 1):
                    if lay.x0 <= X < lay.x1 and y < lay.bottom:
                        c.bg[y, X] = c.bg[y, X] * .7 + np.float32((70, 120, 60)) * .45
                        if (X + y + int(w.t * 9)) % 5 == 0 and c.ch[y, X] == 32:
                            c.ch[y, X], c.fg[y, X] = ord(":"), P.scale(P.GREEN, .8)
    w.overlays.append(ray)
    home = s.y
    try:
        yield from wait(w, 1.4)
        s.held = True
        while s.y > u.y + 5:
            s.y -= w.dt * 4
            yield
        s.hidden, beam["on"] = True, False
        w.say("they took the snail. okay.")
        u.vx, u.vy = 40, -3
        u.leaves = True
        yield from until_gone(u)
        yield from wait(w, 20)
        s.y, s.hidden, s.held, s.fast = home, False, None, 14
        w.pop(s.x - 6, s.y - 5, ["they were", "very nice"], 6, P.GREEN)
        w.say("the snail's back. the snail is faster now.")
        yield from wait(w, 25)
    finally:
        w.overlays.remove(ray)
        s.y, s.hidden, s.held, s.fast = home, False, None, 1.0


@egg("octahedron", "This way up", "she has one of these in a maze", stage=True, weight=2.5, dry=True, when=big)
def octahedron(w):
    lay = w.lay
    x = middle(w)
    a = w.add(S.OCTAHEDRON, x - 5, lay.surface - 4, vy=2.6, fps=4, glow=1.1)
    a.leaves = False
    while a.y < (lay.surface + lay.bottom) / 2 - 6:
        yield
    a.vy = 0
    if w.fish:
        f = min(w.fish, key=lambda f: abs(f.x - x))
        f.held = (x, a.y + 4)
        end = w.t + 14
        while abs(f.x - x) > 7 and w.t < end:
            yield
        f.held = None
    a.alive = False
    w.light.flash += np.float32(P.CYAN) * 1.2
    try:
        while w.roll < math.pi:
            w.roll = min(math.pi, w.roll + w.dt * 1.7)
            yield
        w.say("ʎɐʍ sᴉɥʇ ʇᴉ ǝʞᴉl ʎǝɥʇ")
        yield from wait(w, 20)
        w.light.flash += np.float32(P.rgb("ff7ac0"))
        while w.roll < math.tau:
            w.roll += w.dt * 1.7
            yield
    finally:
        w.roll = 0.0


@egg("afterhours", "After Hours", "there's a door policy", stage=True, weight=3, when=big)
def afterhours(w):
    lay = w.lay
    ax = middle(w)
    ball = w.add(S.MIRRORBALL, ax - 5, lay.surface - 6, vy=2, fps=4, glow=1)
    ball.leaves = False
    rope = lambda c: [c.text(ax, y, "|", P.DIM, clip=lay.glass) for y in range(lay.top, int(ball.y) + 1)]
    cols = [np.float32(c) for c in (P.rgb("ff4fb0"), P.CYAN, P.AMBER, P.GREEN, P.rgb("8a6bff"))]
    s = {"k": 0.0}
    yy, xx = np.mgrid[lay.surface + 1:lay.bottom, lay.x0:lay.x1].astype(np.float32)

    def lights(c):
        beat = (w.t * 124 / 60) % 1
        add = np.zeros((*yy.shape, 3), np.float32)
        for i, col in enumerate(cols):
            an = w.t * .5 + i * math.tau / 5
            cx, cy = ax + math.cos(an) * 62, (lay.surface + lay.bottom) / 2 + math.sin(an * 1.3 + i) * 12
            d = ((xx - cx) / 15) ** 2 + ((yy - cy) / 6) ** 2
            add += np.exp(-d)[..., None] * col * .42
        c.bg[lay.surface + 1:lay.bottom, lay.x0:lay.x1] += add * s["k"] * (1.15 - .55 * beat)
    w.shadows.append(lights)
    w.overlays.append(rope)
    try:
        while ball.y < lay.surface + 4:
            yield
        ball.vy = 0
        w.say("this is after hours. i'm kaia.")
        if w.tank.city:
            w.tank.city.party = 34
        t0 = w.t
        while w.t - t0 < 34:
            s["k"] = min(1, (w.t - t0) / 2, (34 - w.t + t0) / 2)
            hop = .5 if (w.t * 124 / 60) % 1 < .35 else 0
            for f in w.fish:
                f.y -= hop * w.dt * 5 * (1 if int(w.t * 124 / 60) % 2 else -1)
            for l in w.loaches:
                l.mode, l.until = "dance", w.t + 1
            w.eggs.pace = 1.5
            yield
        ball.vy = -4
        ball.leaves = True
        yield from wait(w, 2)
        ball.alive = False
        w.say("good night. somebody has to feed the cat.")
    finally:
        w.eggs.pace = 1.0
        w.shadows.remove(lights)
        w.overlays.remove(rope)


@egg("matrix", "Wake up", "follow the white shrimp", stage=True, weight=2, dry=True, when=deep)
def matrix(w):
    lay = w.lay
    cols = {x: [w.rng.uniform(-30, 0), w.rng.uniform(12, 30)] for x in range(lay.x0, lay.x1, 2)}
    s = {"k": 0.0}
    glyphs = "01<>[]{}/|=+*:.ｱ"[:-1] + "abcdef#$%&"

    def rain(c):
        for x, d in cols.items():
            d[0] += d[1] * w.dt
            if d[0] - 14 > lay.bottom:
                d[0] = w.rng.uniform(-10, 0)
            for i in range(14):
                y = int(d[0]) - i
                if lay.surface < y < lay.bottom and c.ch[y, x] in (32, 58, 46):
                    ch = glyphs[(x * 7 + y * 13 + int(w.t * 6 + x) // 3) % len(glyphs)]
                    c.ch[y, x] = ord(ch)
                    c.fg[y, x] = np.float32(P.rgb("d8ffe6") if i == 0 else P.GREEN) * (s["k"] * (1 - i / 14))
    w.overlays.append(rain)
    try:
        w.say("wake up, ekco.")
        t0, shrimp = w.t, None
        while w.t - t0 < 20:
            u = w.t - t0
            s["k"] = min(1, u / 3, (20 - u) / 3)
            if u > 6 and shrimp is None:
                shrimp = w.cross([f.tinted(P.WHITE) for f in S.SHRIMP], 12, 1.0, z="front", fps=8)
                w.say("follow the white shrimp.")
            yield
    finally:
        w.overlays.remove(rain)


@egg("corner", "Corner hit", "you've waited years for this", stage=True, weight=2, dry=True, when=deep)
def corner(w):
    lay = w.lay
    logo = ["#  # #### # ####", "# #  #  # # #  #", "##   #### # ####", "# #  #  # # #  #", "#  # #  # # #  #"]
    W, H = 16, 5
    x0, x1, y0, y1 = lay.x0, lay.x1 - W, lay.surface + 1, lay.bottom - H
    # walked backwards from the corner, so that it always gets there
    x, y, vx, vy = float(x1), float(y0), -15.0, 4.3
    path, step = [], 1 / 30
    for _ in range(int(26 / step)):
        path.append((x, y, vx > 0, vy > 0))
        x, y = x + vx * step, y + vy * step
        if not x0 <= x <= x1:
            vx, x = -vx, min(max(x, x0), x1)
        if not y0 <= y <= y1:
            vy, y = -vy, min(max(y, y0), y1)
    path.reverse()
    cols = [P.GREEN, P.CYAN, P.AMBER, P.RED, P.PURPLE, P.YELLOW]
    s = {"i": 0, "c": 0}

    def draw(c):
        px, py, *_ = path[min(s["i"], len(path) - 1)]
        for j, r in enumerate(logo):
            for i, ch in enumerate(r):
                if ch == "#":
                    c.text(px + i, py + j, "#", cols[s["c"] % 6], P.scale(cols[s["c"] % 6], .35), clip=lay.glass)
    w.overlays.append(draw)
    try:
        t0 = w.t
        while s["i"] < len(path) - 1:
            old = path[s["i"]]
            s["i"] = min(len(path) - 1, int((w.t - t0) / step))
            if path[s["i"]][2:] != old[2:]:
                s["c"] += 1
            yield
        w.light.flash += np.float32(P.GREEN) * 2
        for i in range(40):
            w.bubs.letter(x1 + w.rng.uniform(-20, 15), y0 + w.rng.uniform(4, 16), w.rng.choice("*+o"), w.rng.choice(cols), 6)
        w.say("CORNER.")
        for _ in range(8):
            s["c"] += 1
            yield from wait(w, .25)
    finally:
        w.overlays.remove(draw)


@egg("fin", "Dun dun", "he had it specially made", stage=True, weight=3, when=lambda w: w.big)
def fin(w):
    lay = w.lay
    way = w.rng.choice((-1, 1))
    start = middle(w) - way * 60
    w.say("nobody panic.")
    top = yield from ebb(w)
    a = w.add(S.SHARK, start, top - 3, vx=way * 7, z="mid", clip=(lay.x0, lay.top, lay.x1, top + 1))
    a.leaves = False
    while a.t < 8:
        w.scare(a.x + 5, top + 2, 40, 2.5, .2)
        yield
    a.alive = False
    b = w.add(S.SHARKLET, a.x, top - 1, vx=way * 7, vy=2.0, fps=5)
    yield from refill(w)
    yield from wait(w, 2.2)
    b.vy = 0
    w.pop(lambda: (b.x - 2, b.y - 4), None, ["hi"], 4, P.AMBER)
    yield from until_gone(b)


@egg("nessie", "Unconfirmed", "one blurry frame", stage=True, weight=2, when=lambda w: w.big)
def nessie(w):
    lay = w.lay
    way = w.rng.choice((-1, 1))
    top = yield from ebb(w)
    a = w.add(S.NESSIE, middle(w) - way * 60, top - 1, vx=way * 5, z="back", bob=.8, clip=(lay.x0, lay.top, lay.x1, top + 3), glow=1)
    a.life = 22
    w.say("i'm not logging that. nobody would believe me.")
    while a.t < a.life - 1.5:
        yield
    a.vy = 3                                               # and under
    yield from until_gone(a)
    yield from refill(w)


@egg("duck", "Rubber duck", "explain it to him, line by line", stage=True, weight=3, when=deep)
def duck(w):
    lay = w.lay
    top = yield from ebb(w)
    a = w.add(S.DUCK, middle(w) - 30, top - 3, vx=1.6, z="mid", bob=.5, clip=(lay.x0, lay.top, lay.x1, top + 2))
    a.life = 26
    lines = ["so the loop starts at zero", "and then i free the...", "oh.", "never mind. thanks."]
    yield from wait(w, 4)
    for l in lines:
        w.pop(lambda: (a.x + 10, top + 2), None, l, 3.4, P.YELLOW)
        yield from wait(w, 4.2)
    yield from until_gone(a)
    yield from refill(w)


@egg("bottle", "Message in a bottle", "somebody down here can write", weight=2.5, dry=True, when=deep)
def bottle(w):
    x = middle(w) + w.rng.randint(-40, 40)
    a = w.add(S.BOTTLE, x, w.lay.surface - 4, vy=3)
    a.leaves = False
    floor = w.tank.floor_at(x + 2)
    while a.y + 6 < floor + 1:
        a.x = x + math.sin(w.t * 1.4) * 1.5
        yield
    a.vy = 0
    yield from wait(w, 1.5)
    w.pop(x - 6, a.y - 7, w.rng.choice(voice.BOTTLED), 9, P.YELLOW)
    yield from wait(w, 14)
    a.alive = False


@egg("hook", "Gone fishing", "level 3, no bait", weight=2.5, when=deep)
def hook(w):
    lay = w.lay
    x = middle(w) + w.rng.randint(-30, 30)
    s = {"y": lay.top, "got": False}
    deep_y = lay.bottom - lay.sand - 5
    boot = w.rng.random() < .8

    def line(c):
        for y in range(lay.top, int(s["y"])):
            c.text(x, y, "|", P.scale(P.MID, .7), clip=lay.glass)
        c.text(x - 2, s["y"], "(_J", P.MID, clip=lay.glass)
        if s["got"]:
            c.stamp(S.BOOT, x - 5, s["y"] + 1, w.light.tint, lay.water)
    w.overlays.append(line)
    try:
        while s["y"] < deep_y:
            s["y"] += w.dt * 7
            yield
        for f in w.fish[:2]:
            f.held = (x + 10, s["y"])
        yield from wait(w, 6)
        for f in w.fish[:2]:
            f.held = None
        s["got"] = boot
        w.pop(x + 4, s["y"] - 6, ["!rpg fish", "> you caught: a boot (common)"] if boot else ["!rpg fish", "> it took the bait"], 5, P.AMBER)
        while s["y"] > lay.top - 5:
            s["y"] -= w.dt * 9
            yield
    finally:
        w.overlays.remove(line)
        for f in w.fish:
            f.held = None


@egg("knight", "Roll for initiative", "very small, very brave", stage=True, weight=2.5, when=deep)
def knight(w):
    r = w.rng
    x = middle(w) + r.randint(-20, 20)
    fl = min(w.tank.floor_at(x), w.tank.floor_at(x + 16))
    k = w.add(S.KNIGHT, x - 18, fl - 4, vx=5, z="front", fps=2)
    d = w.add(S.DRAGON, x + 26, fl - 4, vx=-4, z="front", fps=2)
    k.leaves = d.leaves = False
    d.face = -1
    while k.x < x:
        yield
    k.vx = d.vx = 0
    d.x = x + 9
    hp = [12, 20]
    while min(hp) > 0:
        for who, a in ((1, k), (0, d)):
            roll = 1 + r.randrange(20)
            hit = roll >= 9
            dmg = r.randint(4, 9) if roll < 20 else 14
            word = "NAT 20" if roll == 20 else "nat 1" if roll == 1 else f"d20: {roll}"
            w.pop(a.x - 2, fl - 9, word, 1.3, P.GREEN if hit else P.RED)
            a.x += 2 if who else -2
            yield from wait(w, .3)
            a.x -= 2 if who else -2
            if hit:
                hp[who] -= dmg
                w.burst((d if who else k).x + 4, fl - 3, 4, 2)
            if not who and hit:
                for i in range(6):
                    w.bubs.letter(d.x - 2 - i, fl - 3, "~", P.ORANGE, 3)
            yield from wait(w, 1.4)
            if hp[who] <= 0:
                break
    if hp[1] <= 0:
        d.face, d.vx, d.leaves = 1, 14, True
        w.pop(k.x - 2, fl - 9, ["+1 level", "+40 gold"], 4, P.YELLOW)
    else:
        w.burst(k.x, fl - 3, 14, 2)
        k.alive = False
        w.pop(k.x - 4, fl - 9, ["you wake up", "in camp."], 4, P.RED)
    yield from wait(w, 5)
    k.alive = False
    d.alive = False


@egg("chest", "Loot", "it opens by itself. sure", weight=3, dry=True, when=lambda w: w.tank.chest)
def chest(w):
    x, y = w.tank.chest
    w.eggs.chest_open = True
    try:
        w.burst(x + 8, y, 22, 4)
        w.pop(x, y - 7, ["you found:", w.rng.choice(voice.LOOT)], 7, P.YELLOW)
        yield from wait(w, 8)
        w.burst(x + 8, y, 8, 4)
    finally:
        w.eggs.chest_open = False


@egg("octopus", "Cephalopod", "eight arms, no permissions", weight=2.5, when=lambda w: deep(w))
def octopus(w):
    lay = w.lay
    x = w.tank.chest[0] + 3 if w.tank.chest else middle(w)
    a = w.add(S.OCTO, x, lay.bottom - lay.sand - 6, fps=1.5)
    a.leaves = False
    base = a.frames
    hues = [P.rgb("ff7ac0"), P.GREEN, P.AMBER, P.CYAN, P.rgb("8a6bff")]
    w.burst(x + 5, a.y, 10)
    for i in range(6):
        a.frames = [f.tinted(hues[i % 5], .8) for f in base]
        a.vx = w.rng.choice((-1, 1)) * 7
        a.vy = -2 if i < 3 else 1
        a.y = max(a.y, lay.surface + 3)
        yield from wait(w, 2.2)
    dark = P.scale(P.PANEL, .7)
    cx, cy = a.x + 5, a.y + 2
    puff = {"r": 1.0}

    def ink(c):
        puff["r"] += w.dt * 5
        r, k = puff["r"], max(0, 1 - puff["r"] / 18)
        for y in range(int(cy - r / 2), int(cy + r / 2) + 1):
            for X in range(int(cx - r), int(cx + r) + 1):
                if lay.x0 <= X < lay.x1 and lay.surface < y < lay.bottom and ((X - cx) / r) ** 2 + ((y - cy) * 2 / r) ** 2 < 1 and (X * 7 + y * 5) % 3:
                    c.bg[y, X] = c.bg[y, X] * (1 - k) + np.float32(dark) * k * .5
    a.alive = False
    w.overlays.append(ink)
    yield from wait(w, 3.4)
    w.overlays.remove(ink)


@egg("seahorse", "Wrong tank", "it's freshwater. he hasn't noticed", weight=2, when=deep)
def seahorse(w):
    a = w.cross(S.SEAHORSE, 2.6, w.rng.uniform(.2, .6), bob=1.6)
    a.x += 24 * a.face
    a.life = 40
    yield from until_gone(a)


def golden(k):
    fish = gourami(15 * k, "ffcf3a", "fff2a8", ("ffb52e", "ffe66b"))
    return [fish.picture(i / PHASES) for i in range(PHASES)]


@egg("koi", "Wrong pond", "seen from above, somehow", weight=3, stage=True, when=lambda w: w.big)
def ponds(w):
    lay, r = w.lay, w.rng
    x, way = middle(w), r.choice((-1, 1))
    out = []
    w.say(r.choice(("those are koi. i don't have koi.", "somebody left the pond gate open.", "wrong tank. wrong angle. let them through.")), 6)
    try:
        for i, (ground, patches) in enumerate(r.sample(KOI, 3)):
            fish = koi(34 - 4 * i, ground, patches)
            y = lay.surface + 2 + (lay.bottom - lay.surface - fish.h - 4) * (.12 + .38 * i)
            a = w.add([fish.picture(k / PHASES) for k in range(PHASES)], x - way * (72 + 26 * i) - fish.w / 2, y, vx=way * (9 - i), z="front", fps=11, bob=.6)
            a.leaves = False
            out.append(a)
        while any((a.x + a.width / 2 - x) * way < 95 for a in out):
            w.others = max(.3, w.others - w.dt * .5)
            yield
    finally:
        for a in out:
            a.alive = False
        w.others = 1.0


@egg("wanda", "Wanda", "ask her anything", weight=2.5, when=deep)
def wanda(w):
    a = w.cross(golden(1.1 if w.big else .7), 6, .35, fps=9)
    yield from wait(w, 4)
    w.pop(lambda: (a.x + 8, a.y - 4), None, ["$ fortune", w.rng.choice(voice.FORTUNES)], 9, P.YELLOW)
    yield from until_gone(a)


@egg("cow", "Sea cow", "have you mooed today", weight=1.6, when=deep)
def cow(w):
    art = S.Sprite("            __n__\n  .-------'(oo)_\n /|       |(__)=o\n* |  ||---|\n  `~ ``   ``", "            wwwww\n  wwwwwwwwweeeww\n wwk  kk  wwmmmcc\nw ww kkwwww\n  ww ww   ww")
    a = w.cross(art, 5, .5, bob=1)
    yield from wait(w, 5)
    w.pop(lambda: (a.x + 14, a.y - 4), None, "moo", 3.5, P.TEXT)
    yield from until_gone(a)


# ---------------------------------------------------------------- the radio, and small dramas

@egg("numbers", "Number station", "receiving. never transmitting", weight=2.5, dry=True, when=deep)
def numbers(w):
    x = w.rng.choice(w.stones) + w.rng.randint(-4, 4)
    w.say("somebody's reading out groups again. i just listen.")
    for _ in range(5):
        for i in range(5):
            w.bubs.letter(x + i * 2, w.tank.floor_at(x) - 1, str(w.rng.randrange(10)), P.AMBER, 4)
            yield from wait(w, .45)
        yield from wait(w, 1.3)


@egg("morse", "Dit dah", "read the bubbles", weight=2, dry=True, when=deep)
def morse(w):
    x = w.rng.choice(w.stones) + 6
    for ch in ("-.-", ".-", "..", ".-"):
        for k in ch:
            w.bubs.letter(x, w.tank.floor_at(x) - 1, "=" if k == "-" else "o", P.GREEN, 4)
            if k == "-":
                w.bubs.letter(x + 1, w.tank.floor_at(x) - 1, "=", P.GREEN, 4)
            yield from wait(w, .5)
        yield from wait(w, 1.1)


@egg("race", "The snail race", "bring a chair", stage=True, weight=2, when=lambda w: w.big)
def race(w):
    lay, r = w.lay, w.rng
    x = middle(w) - 17
    fl = min(w.tank.floor_at(x + i) for i in range(0, 36, 6))
    sn = [w.add(S.SNAIL.tinted(c, .6), x, fl - 1 - i * 2, z="front") for i, c in enumerate((P.AMBER, P.CYAN))]
    for a in sn:
        a.leaves = False

    def posts(c):
        for i in range(5):
            c.text(x - 1, fl - i, "|", P.DIM, clip=lay.water)
            c.text(x + 35, fl - i, "#" if i % 2 else "=", P.WHITE, clip=lay.water)
        c.text(x - 3, fl - 5, "START", P.DIM, clip=lay.water)
        c.text(x + 32, fl - 5, "FINISH", P.WHITE, clip=lay.water)
    w.overlays.append(posts)
    try:
        w.say("and they're off.")
        said, end = 0, w.t + 90
        while max(a.x for a in sn) < x + 29 and w.t < end:
            for a in sn:
                a.vx = max(.2, a.vx + r.gauss(0, 1.6) * w.dt + (.8 - a.vx) * w.dt)
            lead = max(sn, key=lambda a: a.x)
            if lead.x > x + 9 + said * 9 and said < 2:
                said += 1
                w.say(("amber" if lead is sn[0] else "cyan") + (" by a nose. snails have noses?" if said == 1 else " still. it's anybody's race. it's two snails' race."))
            yield
        won = max(sn, key=lambda a: a.x)
        for a in sn:
            a.vx = 0
        w.burst(won.x + 3, fl - 3, 16, 3)
        w.pop(won.x - 4, fl - 10, ["WINNER", "of nothing"], 6, P.AMBER if won is sn[0] else P.CYAN)
        w.say("photo finish. took all night.")
        yield from wait(w, 7)
    finally:
        w.overlays.remove(posts)
        for a in sn:
            a.alive = False


@egg("conga", "Conga", "shrimp, single file", weight=1.2, when=lambda w: w.stocked and w.lay.w >= 60)
def conga(w):
    lay = w.lay
    line = [Shrimp(w, lay.x0 - 12 - i * 9) for i in range(7)]
    w.shrimp += line
    t0 = w.t
    try:
        while line[-1].x < lay.x1 + 6:
            for i, s in enumerate(line):
                X = lay.x0 - 12 + (w.t - t0) * 8 - i * 9
                s.held = (X, w.tank.floor_at(min(max(X, lay.x0), lay.x1 - 1)) - 2 - (1.4 if int(w.t * 4 + i) % 4 == 0 else 0))
            yield
    finally:
        w.shrimp = [s for s in w.shrimp if s not in line]


@egg("puff", "Offended", "he takes things personally", weight=2.5, when=lambda w: any(f.name == "puffer" for f in w.fish))
def puff(w):
    f = next(f for f in w.fish if f.name == "puffer")
    w.scare(f.x + 14 * f.face, f.y, 10, 2, .3)
    f.costume = w.kinds["puffed"][0]
    w.pop(lambda: (f.x + 6, f.y - 6), None, w.rng.choice((["!"], ["i said", "GOOD DAY"], ["segfault THIS"])), 2.6, P.YELLOW)
    yield from wait(w, 6)
    f.costume = None
    w.burst(f.x, f.y, 10, 2)


@egg("doom", "It runs", "of course it does", weight=2, dry=True, when=lambda w: w.tank.machine)
def doom(w):
    w.machine.next("doom")
    w.say("yes. it runs that.")
    yield from wait(w, 15)


def listing(book: Logbook) -> str:
    """The logbook, for reading."""
    out = [f"KAIA // AQUARIUM logbook: {sum(k in EGGS for k in book.seen)} of {len(EGGS)} seen, {book.nights} nights", ""]
    for e in EGGS.values():
        n = book.seen.get(e.id, 0)
        out.append(f"  [x] {e.title:<22} seen {n} time{'s' if n != 1 else ''}" if n else f"  [ ] {'?' * len(e.title):<22} {e.hint}")
    return "\n".join(out)


def default_book() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "kaia-aquarium" / "logbook.json"
