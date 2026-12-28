"""Everything in one place: it moves the tank on by a moment and draws it."""
from __future__ import annotations

import math
import random
import time
from typing import NamedTuple

import numpy as np

from . import palette as P
from . import sprites as S
from . import voice
from .eggs import Director
from .fishes import Kind, shelf
from .life import Bubbles, Fish, Flake, Loach, School, Shrimp, Snail
from .room import Machine, Room
from .tank import Layout, Light, Tank
from .visitors import Visitors


def season(now: time.struct_time) -> str:
    m, d = now.tm_mon, now.tm_mday
    if (m, d) in ((12, 31), (1, 1)):
        return "newyear"
    if m == 12 and d >= 12:
        return "xmas"
    if m == 10 and d >= 24:
        return "halloween"
    if (m, d) == (4, 1):
        return "fools"
    return ""


class Footprint(NamedTuple):
    """The centre and size of a passing fish or a shoal in formation."""
    x: float
    y: float
    wide: float
    h: float


class Actor:
    """Something passing through: drawn, moved, and dropped when it has left."""

    def __init__(self, w, frames, x, y, vx=0.0, vy=0.0, z="mid", fps=3.0, bob=0.0, clip=None, glow=1.0, alpha=1.0, life=None):
        self.w, self.frames = w, frames if isinstance(frames, list) else [frames]
        self.x, self.y, self.vx, self.vy, self.z, self.fps, self.bob = x, y, vx, vy, z, fps, bob
        self.clip, self.glow, self.alpha, self.life = clip, glow, alpha, life
        self.t, self.alive, self.face, self.lit = 0.0, True, -1 if vx < 0 else 1, None
        self.leaves = True          # gone once it has crossed

    @property
    def width(self):
        return self.frames[0].w

    def step(self, dt):
        self.t += dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        lay = self.w.lay
        if self.life is not None and self.t > self.life:
            self.alive = False
        if self.leaves and ((self.vx > 0 and self.x > lay.x1 + 2) or (self.vx < 0 and self.x + self.width < lay.x0 - 2)
                            or self.y > lay.h + 9 or self.y < -14):
            self.alive = False

    def draw(self, c):
        if isinstance(self.frames[0], Kind):
            # For a procedural fish, fps counts beats of the tail. Render only
            # the current pose instead of blocking a frame to bake a whole cycle.
            if self.x + self.width <= self.w.lay.x0 or self.x >= self.w.lay.x1:
                return
            f = self.frames[0].picture(self.t * self.fps, self.face)
        else:
            f = self.frames[int(self.t * self.fps) % len(self.frames)]
            if self.face < 0:
                f = f.flip()
        y = self.y + math.sin(self.t * 1.3) * self.bob
        c.stamp(f, self.x, y, self.w.light.tint if self.lit is None else self.lit, self.clip or self.w.lay.water, self.alpha, self.glow)


class World:
    def __init__(self, w: int, h: int, panes: int = 1, seed=None, phase=None, day=1200.0, fish=True, book=None,
                 now=time.localtime, load=None, room=False, tour=False, betta=None):
        self.now = now
        n = now()
        self.season = season(n)
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(self.rng.randrange(1 << 30))
        self.lay = Layout(w, h, panes, room)
        if phase is None:
            phase = (n.tm_hour * 60 + n.tm_min) / 1440
        self.light = Light(phase, day)
        self.tank = Tank(self.lay, self.rng, self.light)
        self.t, self.dt = 0.0, 0.0
        self.stocked = fish
        self.schools: list[School] = []
        self.fish: list[Fish] = []
        self.loaches: list[Loach] = []
        self.shrimp: list[Shrimp] = []
        self.snails: list[Snail] = []
        self.food: list[Flake] = []
        self.actors: list[Actor] = []
        self._passing: list[Footprint] = []
        self.scares: list = []
        self._scares: list = []
        self.overlays: list = []        # drawn over the water: f(canvas)
        self.shadows: list = []         # drawn behind everything in it
        self.pops: list = []            # speech: [x, y, lines, until, colour]
        self.bubs = Bubbles(self)
        self.pace, self.gust, self.backwards, self.hats = 1.0, 0.0, 1, self.season == "xmas"
        self.roll = 0.0                 # the tank turned over, in radians
        self.hidden = False             # nobody in
        self.levels = None              # what the music is doing, 0 to 1 for each band
        self.fast = 1.0
        self.load = load or (lambda: 0.0)
        self._pump = 0.0
        self.note, self.note_t, self.note_until, self._next_note = "", 0.0, 0.0, 4.0
        self._said: list[str] = []
        self.room = Room(self)
        self.machine = Machine(self)
        self.stones = [int(a + (b - a) * (.12 if i % 2 == 0 else .9)) for i, (a, b) in enumerate(self.lay.panes)]
        self.stones = [min(max(x, self.lay.x0 + 6), self.lay.x1 - 7) for x in self.stones]
        self.visitors = Visitors(self, seed, tour, betta)
        self._stock()
        if self.season == "fools":
            self.backwards = -1
        self.eggs = Director(self, book)
        self._phase = self.light.name

    # -- who is in it

    def tank_width(self):
        a, b = self.lay.panes[0]
        return min(b, self.lay.x1) - max(a, self.lay.x0)

    @property
    def big(self):
        """Room enough for the set pieces."""
        return self.tank_width() >= 100 and self.lay.bottom - self.lay.surface >= 26

    def _stock(self):
        if not self.stocked:
            return
        lay = self.lay
        deep = lay.bottom - lay.surface
        scale = max(.5, min(1.15, deep / 34, self.tank_width() / 125))
        self.kinds = kinds = shelf(scale, self.visitors.resident)
        shared = len(lay.panes) > 1
        for i, (a, b) in enumerate(lay.panes):
            pane = (max(a, lay.x0), min(b, lay.x1))
            wide = pane[1] - pane[0]
            if wide < 8 or deep <= lay.sand + 2:
                continue
            area = wide * (deep - lay.sand)
            # A neighbouring shoal can cross the seam. Leave space for it and
            # for a visitor, even on very wide or unusually tall displays.
            n = max(4, min(24, round(math.sqrt(area) / 4)))
            if shared:
                n = max(4, round(n * .75))
            self.schools.append(School(self, S.NEON, n, pane))
            if wide >= 60 and deep >= 14:
                self.schools.append(School(self, S.EMBER, max(4, n * 3 // 10), pane, 6.5, (.45, .95), .8))
            roomy = wide >= 130 and deep >= 30 and area >= 4800
            if roomy and i == 0:
                self.schools.append(School(self, S.FRY, 5, pane, 5.5, (.02, .3), .6))

            def new(name, speed, band, flap, z=1):
                kind = kinds[name][i % len(kinds[name])]
                self.fish.append(Fish(self, name, kind, speed, band, z, flap, pane))

            if wide >= 100 and deep >= 26:
                if i == 0:
                    new("betta", 1.9, (.05, .5), .4, 0)
                if i or roomy:
                    new("angel", 2.2, (.1, .7), .4)
            if wide >= 48 and deep >= 14:
                if roomy or (not self.big and (area >= 2200 or i < len(lay.panes) - 1)):
                    new("gourami", 2.6, (.2, .75), .6)
                if i == len(lay.panes) - 1:
                    new("puffer", 2.4, (.3, .9), .9)
            if wide >= 30 and deep >= 10:
                new("cory", 3.6, (.97, 1), .8)
            span = max(1, wide - 20)
            if i == 0:
                self.loaches.append(Loach(self, pane[0] + 10 + self.rng.random() * span))
            self.shrimp.append(Shrimp(self, pane[0] + 8 + self.rng.random() * span))
        self.snails = [Snail(self) for _ in range(max(1, min(2, lay.w // 90)))]

    @property
    def neons(self):
        """The biggest shoal: the one that can spell."""
        return max((s for s in self.schools if s.frames is S.NEON), key=len, default=None)

    @property
    def swimmers(self):
        guest = self.visitors.current
        return [*self.fish, guest] if guest else self.fish

    @property
    def obstacles(self):
        return [*self.swimmers, *self._passing] if self._passing else self.swimmers

    def _make_room(self):
        """Steer around the action without dimming fish elsewhere in the tank."""
        self._passing.clear()
        for a in self.actors:
            k = a.frames[0]
            if isinstance(k, Kind) and a.alive:
                self._passing.append(Footprint(a.x + k.w / 2, a.y + k.h / 2, k.w, k.height))
        for school in self.schools:
            if school.seats is not None:
                lo, hi = school.seats.min(0), school.seats.max(0)
                x, y = (lo + hi) / 2
                width, height = hi - lo
                self._passing.append(Footprint(x, y, width + 6, height + 1))

    def count(self):
        return sum(map(len, self.schools)) + len(self.swimmers) + len(self.loaches)

    # -- what things in it can ask for

    def bubble(self, x, y, speed=None):
        self.bubs.add(x, y, speed)

    def burst(self, x, y, n=12, spread=3.0):
        for _ in range(n):
            self.bubble(x + self.rng.gauss(0, spread), y + self.rng.gauss(0, spread * .4))

    def scare(self, x, y, r=24, force=5.0, secs=.5):
        self._scares.append((x, y, r, force, self.t + secs))

    def feed(self, x=None, n=14):
        lay = self.lay
        x = self.rng.uniform(lay.x0 + 14, lay.x1 - 14) if x is None else x
        for _ in range(n):
            if len(self.food) < 60:
                self.food.append(Flake(min(max(x + self.rng.gauss(0, 5), lay.x0 + 2), lay.x1 - 3), lay.surface + 1 + self.rng.random() + self.tank.level, self.rng))

    def eat(self, flake):
        if flake in self.food:
            self.food.remove(flake)
            if self.rng.random() < .25:
                self.bubble(flake.x, flake.y)

    def add(self, *a, **k) -> Actor:
        actor = Actor(self, *a, **k)
        self.actors.append(actor)
        return actor

    def cross(self, frames, speed, y=.5, z="mid", way=None, bob=.6, fps=3.0, pane=None, **k) -> Actor:
        """Something swims through from one side to the other. `y` is how far down, 0 to 1."""
        lay, f = self.lay, frames[0] if isinstance(frames, list) else frames
        way = way or self.rng.choice((-1, 1))
        a, b = lay.x0, lay.x1
        lo, hi = lay.surface + 2, lay.bottom - lay.sand - f.h
        return self.add(frames, (a - f.w - 1) if way > 0 else b + 1, lo + max(0, hi - lo) * y, way * speed, 0, z, fps, bob, **k)

    def pop(self, x, y, lines, secs=5.0, colour=P.TEXT):
        """A few words in a box beside something."""
        lines = [lines] if isinstance(lines, str) else lines
        p = [x, y, lines, self.t + secs, colour]
        self.pops.append(p)
        return p

    def say(self, text, secs=None):
        self.note, self.note_t, self.note_until = text, self.t, self.t + (secs or 7 + len(text) * .09)
        self._next_note = self.note_until + self.rng.uniform(9, 26)

    def _chatter(self):
        pool = voice.NOTES if self.stocked else voice.EMPTY
        if self.light.night and self.rng.random() < .45:
            pool = voice.NIGHT
        left = [n for n in pool if n not in self._said] or pool
        line = self.rng.choice(left)
        self._said = (self._said + [line])[-26:]
        self.say(line)

    def tap(self, x, y):
        """Somebody tapped the glass."""
        self.scare(x, y, 34, 7, .7)
        rings = [0.0]

        def ring(c):
            rings[0] += self.dt
            r = rings[0] * 26
            for i in range(int(12 + r * 2)):
                a = i * math.tau / int(12 + r * 2)
                c.text(x + math.cos(a) * r, y + math.sin(a) * r / 2, "·", P.scale(P.TEXT, max(0, .8 - rings[0])), clip=self.lay.glass)
            if rings[0] > .8:
                self.overlays.remove(ring)
        self.overlays.append(ring)

    # -- time

    def step(self, dt):
        dt = min(dt, .12)
        self.dt = dt
        self.t += dt
        self.light.update(dt * self.fast)
        if self.light.name != self._phase:
            self._phase = self.light.name
            lines = {"sunrise": voice.DAWN, "sunset": voice.DUSK, "moonlight": voice.NIGHT}.get(self._phase)
            if lines and self.t > 5:
                self.say(self.rng.choice(lines))
        self._scares = [s for s in self._scares if s[4] > self.t]
        self.scares = [s[:4] for s in self._scares]
        self.gust *= math.exp(-dt * .8)
        calm = .62 if self.light.night else 1.0
        self.pace += (calm * self.eggs.pace - self.pace) * min(1, dt)
        self.eggs.step(dt)
        if not self.hidden:
            self.visitors.step(dt)
            self._make_room()
            for group in (self.schools, self.fish, self.loaches, self.shrimp):
                for one in group:
                    one.step(dt)
        for s in self.snails:
            s.step(dt)
        for a in self.actors:
            a.step(dt)
        self.actors = [a for a in self.actors if a.alive]
        for f in self.food:
            f.y += dt * 1.5
            f.x += math.sin(self.t * 1.7 + f.ph) * dt * 1.6
        self.food = [f for f in self.food if f.y < self.tank.floor_at(f.x)]
        self._air(dt)
        self.bubs.step(dt)
        self.machine.step(dt)
        self.room.step(dt)
        self.pops = [p for p in self.pops if p[3] > self.t]
        if self.t > self._next_note and self.t > self.note_until:
            self._chatter()

    def _air(self, dt):
        """The air stones, which keep time with the machine's load, or with the music when there is some;
        and the plants, which give off a little of their own when the light is up."""
        r, lay = self.rng, self.lay
        self._pump += dt
        if self.levels is not None and max(self.levels) > .02:
            n = len(self.levels)
            for x in self.stones:
                for i, v in enumerate(self.levels):
                    if r.random() < dt * 13 * v * v:
                        bx = x + (i - n / 2) * 1.6
                        if lay.x0 < bx < lay.x1:
                            self.bubble(bx, self.tank.floor_at(bx) - 1, 5 + 7 * v)
        else:
            rate = min(9, 2.2 + self.load() * .35)
            for x in self.stones:
                if r.random() < dt * rate:
                    self.bubble(x + r.gauss(0, .7), self.tank.floor_at(x) - 1)
        tips = self.tank.plants.tips
        if tips and self.light.rays > .7 and r.random() < dt * 2.2:
            x, y = r.choice(tips)
            self.bubble(x, y, 2.4)

    # -- the picture

    def draw(self, c):
        lay, tank, t, dt = self.lay, self.tank, self.t, self.dt
        self.room.draw_back(c)
        tank.draw_water(c, t)
        for f in list(self.shadows):
            f(c)
        self._actors(c, "far")
        tank.draw_back(c, t, dt, self.gust)
        fish = [] if self.hidden else self.fish
        for f in fish:
            if f.z == 0:
                f.draw(c)
        tank.draw_sand(c, t)
        tank.draw_decor(c)
        if tank.machine:
            self.machine.draw(c, *tank.machine)
        if tank.chest:
            x, y = tank.chest
            sp = S.CHEST_OPEN if self.eggs.chest_open else S.CHEST
            c.stamp(sp, x, y + S.CHEST.h - sp.h, self.light.tint, lay.water)
        for x in self.stones:
            c.text(x - 1, tank.floor_at(x) - 1, "(#)", P.scale(P.DIM, float(self.light.tint.mean())), clip=lay.water)
        self._actors(c, "back")
        if not self.hidden:
            for school in self.schools:
                if school.seats is None:
                    school.draw(c)
            for f in fish:
                if f.z:
                    f.draw(c)
            for group in (self.loaches, self.shrimp):
                for one in group:
                    one.draw(c)
            self.visitors.draw(c)
        k = np.maximum(self.light.tint, .5)
        for f in self.food:
            c.text(f.x, f.y, f.ch, np.float32(f.col) * k, clip=lay.water)
        self._actors(c, "mid")
        tank.draw_front(c, t, self.gust)
        self.bubs.draw(c)
        for s in self.snails:
            s.draw(c)
        self._actors(c, "front")
        if not self.hidden:
            # Let the letters pass in front of the scenery and the other fish.
            for school in self.schools:
                if school.seats is not None:
                    school.draw(c)
        for f in list(self.overlays):
            f(c)
        self._pops(c)
        if self.roll:
            self._turn(c)
        tank.draw_glass(c)
        if lay.room:
            self.room.draw(c)
            self._actors(c, "room")
            self._hud(c)

    def _actors(self, c, z):
        for a in self.actors:
            if a.z == z:
                a.draw(c)

    def _pops(self, c):
        lay = self.lay
        for x, y, lines, _, col in self.pops:
            if callable(x):
                x, y = x()
            wide = max(map(len, lines))
            x = int(min(max(x, lay.x0 + 1), lay.x1 - wide - 5))
            y = int(min(max(y, lay.surface + 1), lay.bottom - len(lines) - 3))
            edge, bg = P.scale(col, .55), P.scale(P.PANEL, .75)
            c.text(x, y, "." + "-" * (wide + 2) + ".", edge, bg, clip=lay.glass)
            for i, l in enumerate(lines):
                c.text(x, y + 1 + i, "| " + " " * wide + " |", edge, bg, clip=lay.glass)
                c.text(x + 2, y + 1 + i, l, col, bg, clip=lay.glass)
            c.text(x, y + 1 + len(lines), "`" + "-" * (wide + 2) + "'", edge, bg, clip=lay.glass)

    _UPSIDE = {ord(a): ord(b) for a, b in zip("/\\^v'.`,_-MWVA|", "\\/v^.',`-_WMAV|")}

    def _turn(self, c):
        """The glass and all that is in it, turned over about its middle."""
        x0, y0, x1, y1 = self.lay.glass
        k = math.cos(self.roll)
        mid = (y0 + y1 - 1) / 2
        rows = np.arange(y0, y1)
        src = mid + (rows - mid) / (k if abs(k) > .03 else .03)
        ok = (src > y0 - .5) & (src < y1 - .5)
        s = np.clip(np.round(src), y0, y1 - 1).astype(int)
        for a in (c.ch, c.fg, c.bg):
            a[y0:y1, x0:x1] = a[s, x0:x1]
        if not ok.all():
            c.ch[y0:y1, x0:x1][~ok] = 32
            c.bg[y0:y1, x0:x1][~ok] = P.scale(P.BG, 1.4)
        if k < 0:
            part = c.ch[y0:y1, x0:x1]
            for a, b in ((47, 92), (94, 118), (39, 46), (96, 44)):
                m, n = part == a, part == b
                part[m], part[n] = b, a

    def _hud(self, c):
        lay, y = self.lay, self.lay.hud
        a, b = lay.panes[0]
        x = max(a, lay.x0) + 1
        end = min(b, lay.x1) - 1 if len(lay.panes) > 1 else lay.x1 - 1
        c.text(x, y, " KAIA // AQUARIUM ", P.BG, P.GREEN)
        x += 20
        L = self.light
        n = self.count()
        parts = [(f"{L.clock()} {L.name}", P.AMBER),
                 ("fish: undecided" + (f" ({n} on trial)" if n else "") if self.stocked else "fish: 0, still deciding", P.CYANSOFT),
                 (f"{76.4 + .3 * math.sin(self.t / 70):.1f}F", P.DIM), (f"pH {6.8 + .04 * math.sin(self.t / 110):.1f}", P.DIM),
                 (f"seen {self.eggs.found}/{self.eggs.total}", P.DIM)]
        two = len(lay.panes) > 1
        room = end - x - (0 if two else 46)
        for s, col in parts:
            if len(s) + 3 > room:
                break
            c.text(x, y, s, P.scale(col, .85))
            c.text(x + len(s) + 1, y, "/", P.LINE)
            x += len(s) + 3
            room -= len(s) + 3
        if two:
            x, end = lay.panes[1][0] + 2, lay.x1 - 2
        if self.note and self.t < self.note_until:
            n = int((self.t - self.note_t) * 28)
            out = max(0, min(1, (self.note_until - self.t) / 1.2))
            s = ("kaia> " + self.note)[:max(0, end - x - 1)]
            c.text(x, y, s[:6], P.scale(P.GREEN, .9 * out))
            c.text(x + 6, y, s[6:6 + n], P.scale(P.TEXT, .9 * out))
            if n < len(s) or self.t % 1 < .55:
                c.text(x + min(len(s), 6 + n), y, "█", P.scale(P.GREEN, .8 * out))
