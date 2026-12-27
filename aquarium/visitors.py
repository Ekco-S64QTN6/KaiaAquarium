"""Passers-by. One crosses the entire aquarium, even when it spans monitors."""
from __future__ import annotations

import math
import random

from . import palette as P
from .fishes import BETTAS
from .life import draw_fish
from .species import SPECIES


class Visit:
    def __init__(self, w, key, rng, tour):
        self.w, self.key, self.spec = w, key, SPECIES[key]
        lay = w.lay
        scale = min(1.15, max(.5, (lay.bottom - lay.surface) / 34), w.tank_width() / 82)
        self.kind = k = self.spec.build(scale)
        self.h, self.wide = k.height, k.w - 2
        self.face = rng.choice((-1, 1))
        self.turn = self.tail_turn = self.face
        self.effort = 1.
        self.x = lay.x0 - k.w / 2 - 1 if self.face > 0 else lay.x1 + k.w / 2 + 1
        self.distance = lay.x1 - lay.x0 + k.w + 2
        self.speed = self.distance / 9 if tour else max(self.spec.speed, self.distance / 30)
        self.phase, self.offset = rng.random(), rng.random() * math.tau
        self.depth = self.spec.depth + rng.uniform(-.08, .08)
        self.y = self.altitude(0)
        self.travel = self.age = self.pitch = self.boost = 0.
        self.inspect = rng.uniform(.36, .64) * self.distance
        self.pause = None
        self.leaving = False

    def altitude(self, t):
        w, lay = self.w, self.w.lay
        low = lay.surface + w.tank.level + 1 + self.h / 2
        high = lay.bottom - lay.sand - self.h / 2
        path = math.sin(.56 * t + self.offset) + .34 * math.sin(1.31 * t + self.offset)
        depth = min(.96, max(.04, self.depth + (.04 if self.key == "hatchet" else .12) * path))
        return low + max(0, high - low) * depth

    def step(self, dt):
        w = self.w
        self.age += dt
        # The small, fast fish dart and coast. Broad fins pull more evenly.
        fast = self.key in ("guppy", "danio", "barb", "sword", "plakat")
        pulse = math.sin(self.age * (2.6 if fast else 1.24) + self.offset)
        drive = 1 + (.55 if fast else .18) * pulse
        glance = 0.
        if self.travel >= self.inspect and self.pause is None:
            self.pause = self.age
        if self.pause is not None and self.age - self.pause < 2.4 and not self.leaving:
            look = math.sin(math.pi * (self.age - self.pause) / 2.4) ** 2
            if self.key == "knife":
                drive -= 2.2 * look  # back up without turning around
            elif self.key in BETTAS or self.key in ("discus", "goldfish", "molly"):
                glance = min(1, look * 1.15)
                drive *= 1 - glance
        startled = any(math.hypot(x - self.x, 2 * (y - self.y)) < radius for x, y, radius, _ in w.scares)
        if startled:
            drive = max(drive, 2)
            glance = 0
        self.turn += max(-dt * 2, min(dt * 2, self.face * (1 - glance) - self.turn))
        self.tail_turn += (self.turn - self.tail_turn) * (1 - math.exp(-dt / .19))
        speed = self.speed * drive * min(1.65, max(.76, w.pace))
        if self.leaving:
            self.boost = min(1, self.boost + dt * 2)
            speed = max(speed, self.distance / 4 * self.boost)
        self.travel += speed * dt
        self.x += self.face * speed * dt
        y = self.altitude(self.age)
        lift = math.tanh((self.y - y) / dt) * .64 if dt > 0 else 0
        self.pitch += (lift - self.pitch) * min(1, dt * 4)
        self.y = y
        self.effort += (abs(drive) + self.boost - self.effort) * min(1, dt * 5)
        self.phase += dt * self.spec.beat * (.56 + .44 * abs(drive) + .3 * glance + .6 * self.boost)
        return self.travel >= self.distance

    def draw(self, c):
        draw_fish(self.w, c, self.kind, self.x, self.y, self.phase,
                  self.turn, self.tail_turn, self.pitch, self.effort)


class Visitors:
    def __init__(self, w, seed, tour=False, resident=None):
        self.w, self.tour = w, tour
        self.rng = random.Random(seed)
        self.resident = resident or self.rng.choice(list(BETTAS))
        self.current: Visit | None = None
        self.pending = None
        self.bag = []
        self.next_at = 0 if tour else self.rng.uniform(3, 6)

    @property
    def enabled(self):
        lay = self.w.lay
        return self.w.stocked and self.w.tank_width() >= 48 and lay.bottom - lay.surface >= 14

    def pick(self, requested=None):
        if not self.bag:
            # Space out the bettas and see the whole collection before a repeat.
            fish = [key for key in SPECIES if key not in BETTAS]
            bettas = [key for key in BETTAS if key != self.resident or not self.w.big or self.tour]
            self.rng.shuffle(fish)
            self.rng.shuffle(bettas)
            gaps = sorted(self.rng.sample(range(len(fish) + 1), len(bettas)), reverse=True)
            for i, key in zip(gaps, bettas):
                fish.insert(i, key)
            self.bag = fish
        if requested:
            if requested in self.bag:
                self.bag.remove(requested)
            return requested
        return self.bag.pop()

    def invite(self, key=None):
        if not self.enabled:
            return None
        self.pending = self.pick(key)
        self.next_at = self.w.t
        if self.current:
            self.current.leaving = True
        return SPECIES[self.pending].name

    def step(self, dt):
        w = self.w
        if self.current:
            if self.current.step(dt):
                self.current = None
                if not self.pending:
                    self.next_at = w.t + (.6 if self.tour else self.rng.uniform(6, 15))
        elif self.enabled and w.t >= self.next_at and not w.eggs.on_stage():
            self.current = Visit(w, self.pending or self.pick(), self.rng, self.tour)
            self.pending = None

    def draw(self, c):
        if self.current:
            self.current.draw(c)
            if self.tour and self.w.others > .9:
                lay = self.w.lay
                label = f" {self.current.key} / {self.current.spec.name} "
                c.text(lay.x0 + 1, lay.bottom - 2, label, P.GREEN, P.PANEL, clip=lay.water)
