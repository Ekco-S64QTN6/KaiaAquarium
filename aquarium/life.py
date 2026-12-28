"""What lives in the tank: how each kind swims, hides, eats and gets out of the way."""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from . import palette as P
from . import sprites as S


class School:
    """A shoal. Everyone keeps near the others, faces the way they face, and leaves room.

    `seats`, when set, is a place for each fish instead: that is how they spell."""

    def __init__(self, w, frames, n, pane, speed=8.0, band=(.12, .7), glow=.95):
        self.w, self.frames, self.speed, self.band, self.pane, self.glow = w, frames, speed, band, pane, glow
        r, lay = w.nprng, w.lay
        self.goal = self._destination(*pane)
        cx, cy = self.goal
        # Try a few nearby spots per fish so even the first frame has space
        # between neighbours. Keep the whole school inside its starting pane.
        xs = np.clip(r.normal(cx, 12, (n, 8)), pane[0] + 3, pane[1] - 3)
        ys = np.clip(r.normal(cy, 3.5, (n, 8)), lay.surface + 2, lay.bottom - lay.sand - 1)
        self.p = np.empty((n, 2))
        for i in range(n):
            dx = xs[i] - self.p[:i, 0, None]
            dy = ys[i] - self.p[:i, 1, None]
            spacing = np.hypot(dx, dy * 3).min(axis=0, initial=8)
            j = spacing.argmax()
            self.p[i] = xs[i, j], ys[i, j]
        self.v = np.column_stack([r.normal(speed * r.choice([-1, 1]), 1, n), r.normal(0, .3, n)])
        self.phase = r.uniform(0, 9, n)
        self.face = np.where(self.v[:, 0] < 0, -1, 1)
        self.turn = self.face.astype(float)
        self.until = 0.0
        self.seats = None

    def __len__(self):
        return len(self.p)

    def _destination(self, a, b):
        """Give neighbouring shoals different destinations, even across panes."""
        w, lay, r = self.w, self.w.lay, self.w.nprng
        margin = min(22, (b - a) * .22)
        top = lay.surface + 2 + w.tank.level
        depth = max(0, lay.bottom - lay.sand - 1 - top)
        others = [s for s in w.schools if s is not self]
        best = -1
        for _ in range(8):
            x = r.uniform(a + margin, b - margin)
            y = top + depth * r.uniform(*self.band)
            space = math.inf
            for school in others:
                sx, sy = school.goal
                # Prefer different stretches of glass for the two big shoals.
                if self.frames is school.frames is S.NEON:
                    space = min(space, abs(x - sx) * .5)
                else:
                    space = min(space, math.hypot(x - sx, 3 * (y - sy)))
            if space > best:
                best, goal = space, (x, y)
                if best >= 70:
                    break
        return np.array(goal)

    def step(self, dt):
        w, lay = self.w, self.w.lay
        n = len(self.p)
        if not n:
            return
        if self.seats is not None:
            k = min(n, len(self.seats))
            d = np.zeros((n, 2))
            d[:k] = self.seats[:k] - self.p[:k]
            if k < n:                               # no seat: hang about underneath
                d[k:] = np.column_stack([np.sin(w.t * .4 + self.phase[k:]) * 5, np.cos(w.t * .3 + self.phase[k:]) * .8])
            dist = np.hypot(d[:, 0], d[:, 1] * 2)
            lim = np.minimum(34, dist * 3)[:, None]
            want = d / np.maximum(dist, .01)[:, None] * lim
            self.v += (want - self.v) * min(1, dt * 5)
            self.p += self.v * dt
            near = dist < .7
            self.p[near] += d[near] * min(1, dt * 6)
            turning = np.abs(self.v[:, 0]) > 1.6
            self.face = np.where(turning, np.sign(self.v[:, 0]).astype(int), np.where(near, 1, self.face))
            self.turn[:] = self.face
            self.phase += dt * (1.4 + np.abs(self.v[:, 0]) * .5)
            return
        if w.t > self.until:
            cx = self.p[:, 0].mean()
            self.goal = self._destination(max(lay.x0, cx - 120), min(lay.x1, cx + 120))
            self.until = w.t + w.nprng.uniform(5, 14)
        q = self.p * (.72, 2)                       # a row is twice as tall as a column is wide, and a fish is long
        d = q[None] - q[:, None]
        dd = np.hypot(d[..., 0], d[..., 1]) + 1e-6
        near = (dd < 26) & (dd > 1e-3)
        cnt = np.maximum(near.sum(1), 1)[:, None]
        mid = np.einsum("ij,ijk->ik", near, d) / cnt
        head = (near @ self.v) / cnt
        close = np.maximum(7.5 - dd, 0)
        if self.frames is S.NEON and w.big:
            # Leave enough space for the extra row of blue above each tetra.
            close += 6.5 * np.maximum(5.8 - dd, 0)
        close *= dd > 1e-3
        away = -np.einsum("ij,ijk->ik", close / dd, d)
        g = (self.goal - self.p) * (1, 2)
        g /= np.maximum(np.hypot(g[:, 0], g[:, 1]), 1)[:, None]
        a = mid * .16 + (head - self.v * (cnt > 1)) * .5 + away * .75 + g * (4.2, 2.0)
        a += w.nprng.normal(0, 1.8, (n, 2)) * (1, .7)
        # Separate shoals can pass one another without merging into a single mass.
        for school in w.schools:
            if school is self:
                continue
            s = (self.p - school.p.mean(0)) * (1, 2)
            far = np.hypot(s[:, 0], s[:, 1]) + .1
            a += s * (np.maximum(0, 24 - far) / far * .55)[:, None]
        for x, y, r, force in w.scares:
            s = (self.p - (x, y)) * (1, 2)
            far = np.hypot(s[:, 0], s[:, 1]) + .1
            a += s / far[:, None] * (np.clip(r - far, 0, None) * force)[:, None]
        obstacles = w.obstacles
        if obstacles:                                   # round the big ones, over or under
            centres = [(f.x, f.y) for f in obstacles]
            radii = [(f.wide / 2 + 7, f.h / 2 + 3) for f in obstacles]
            s = (self.p[:, None] - centres) / radii
            far = np.hypot(s[..., 0], s[..., 1]) + .05
            a += np.einsum("ij,ijk->ik", np.maximum(1.2 - far, 0) / far, s) * (26, 44)
        if w.food:
            f = np.array([(b.x, b.y) for b in w.food])
            s = (f[None] - self.p[:, None]) * (1, 2)
            far = np.hypot(s[..., 0], s[..., 1])
            j = far.argmin(1)
            m = far[np.arange(n), j]
            a += (s[np.arange(n), j] / np.maximum(m, .5)[:, None]) * ((m < 34) * 13)[:, None]
            # Indices refer to the original flakes. Two mouths may reach the same one.
            for index in sorted(set(j[m < 2.4][:4]), reverse=True):
                w.eat(w.food[index])
        self.v += a * dt * 2.2
        self.v[:, 1] *= 1 - min(1, dt * 1.6)
        sp = np.hypot(self.v[:, 0], self.v[:, 1])
        lim = self.speed * (2.6 if w.scares else 1.7 if w.food else 1) * w.pace
        self.v *= (np.where(sp > lim, 1 - min(1, dt * 4) * (1 - lim / np.maximum(sp, .01)), 1) *
                   np.where(sp < lim * .45, 1 + dt * 1.5, 1))[:, None]
        self.p += self.v * dt
        x0, x1, y0, y1 = lay.x0 + 4, lay.x1 - 4, lay.surface + 1.5 + w.tank.level, lay.bottom - lay.sand - 1
        for k, lo, hi in ((0, x0, x1), (1, y0, y1)):
            under, over = self.p[:, k] < lo, self.p[:, k] > hi
            self.v[under, k] += dt * 60 * (1 if k == 0 else .5)
            self.v[over, k] -= dt * 60 * (1 if k == 0 else .5)
            self.p[:, k] = np.clip(self.p[:, k], lo - 3 * (k == 0), hi + 3 * (k == 0))
        turn = np.abs(self.v[:, 0]) > 1.1
        self.face[turn] = np.sign(self.v[turn, 0]).astype(int)
        self.turn += np.clip(self.face - self.turn, -5 * dt, 5 * dt)
        self.phase += dt * (2 + np.minimum(sp, 15) * .68)

    def draw(self, c):
        w = self.w
        if not len(self):
            return
        clip = w.lay.water
        # A blue streak above the red tail. Keep the one-row fish when they
        # spell: the dots of a letter can be just one line apart.
        frames = self.frames
        turns = None
        if self.seats is None:
            if frames is S.NEON:
                frames, turns = (S.NEON_FULL, S.NEON_TURN) if w.big else (S.NEON, S.NEON_SMALL_TURN)
            elif frames is S.EMBER:
                turns = S.EMBER_TURN
        glow = 1.25 if self.seats is not None else self.glow
        glint = glow * (.94 + .14 * np.cos(self.phase * .7 + self.p[:, 0] * .17))
        poses = []
        for i in range(len(self.p)):
            f = frames[int(self.phase[i]) % len(frames)]
            facing = self.turn[i] if turns else self.face[i]
            if turns and abs(facing) < .85:
                f = turns[2 if abs(facing) < .22 else 1 if abs(facing) < .52 else 0]
            if facing * w.backwards < 0:
                f = f.flip()
            poses.append(f)
        # These sprites all have transparent backgrounds. Light and clip a
        # whole shoal in one pass, retaining drawing order where fish cross.
        x = np.rint(self.p[:, 0] - np.array([f.w for f in poses]) * .5).astype(int)
        y = np.rint(self.p[:, 1] - [f.h for f in poses] + 1).astype(int)
        owner = np.repeat(np.arange(len(poses)), [len(f.ch) for f in poses])
        xs = x[owner] + np.concatenate([f.dx for f in poses])
        ys = y[owner] + np.concatenate([f.dy for f in poses])
        glowing = np.concatenate([f.glow for f in poses])
        light = np.maximum(w.light.tint, (glint.astype(np.float32)[owner] * glowing)[:, None])
        c.cells(xs, ys, np.concatenate([f.ch for f in poses]),
                np.concatenate([f.fg for f in poses]) * light, clip)


class Fish:
    """One that goes about on its own."""

    def __init__(self, w, name, kind, speed=3.2, band=(.2, .75), z=1, flap=.5, pane=None):
        self.w, self.name, self.kind, self.speed, self.band, self.z, self.flap = w, name, kind, speed, band, z, flap
        self.h, self.wide = kind.height, kind.w - 2
        r, lay = w.rng, w.lay
        a, b = pane or (lay.x0, lay.x1)
        self.x, self.y = self._destination(a, b, spawning=True)
        self.vx, self.vy = r.choice((-1, 1)) * speed, 0.0
        self.face = 1 if self.vx > 0 else -1
        self.goal, self.until, self.phase = (self.x, self.y), 0.0, r.random() * 9
        self.turn = float(self.face)  # 1 facing right, -1 left, between them on its way round
        self.tail_turn = self.turn
        self.pitch = 0.0
        self.effort = 1.0
        self.pause_until = 0.
        self.costume = None          # another kind it looks like for a while
        self.held = None             # (x, y): told where to be
        self.gone = False

    def _level(self):
        lay = self.w.lay
        lo, hi = lay.surface + self.w.tank.level + 1 + self.h / 2, lay.bottom - lay.sand - self.h / 2 + .5
        return lo + max(0, hi - lo) * self.w.rng.uniform(*self.band)

    def _destination(self, a, b, spawning=False):
        """Pick a clear patch of water, or the least crowded spot in a small tank."""
        others = [f for f in self.w.fish if f is not self]
        margin = min((b - a) / 2, self.wide / 2 + 3)
        best = -1
        for _ in range(16 if spawning else 6):
            x, y = self.w.rng.uniform(a + margin, b - margin), self._level()
            space = math.inf
            for f in others:
                fx, fy = (f.x, f.y) if spawning else f.goal
                space = min(space, max(abs(x - fx) / ((self.wide + f.wide) / 2 + 5),
                                       abs(y - fy) / ((self.h + f.h) / 2 + 2)))
            if space > best:
                best, goal = space, (x, y)
                if best >= 1.2:
                    break
        return goal

    def step(self, dt):
        w, lay, r = self.w, self.w.lay, self.w.rng
        food = min(w.food, key=lambda b: abs(b.x - self.x) + 2 * abs(b.y - self.y), default=None) if w.food else None
        hurry, inspect = 1.0, 0.
        if self.held or food or w.scares or self.costume:
            self.pause_until = 0.
        if self.held:
            gx, gy = self.held
            hurry = 2.2
        elif food and abs(food.x - self.x) < 40:
            gx, gy, hurry = food.x, food.y, 2.4
            if abs(gx - self.x) < self.wide / 2 + 1 and abs(gy - self.y) < self.h / 2 + .6:
                w.eat(food)
        else:
            arrived = self.until > 0 and abs(self.goal[0] - self.x) < 3
            if (arrived and not self.pause_until and self.name in ("betta", "gourami", "puffer")
                    and not (food or w.scares or self.costume or w.eggs.on_stage()) and r.random() < .35):
                self.pause_until = w.t + 2.6
            if w.t < self.pause_until:
                # Hover and look through the glass, braking with the side fins.
                inspect = 1.
            elif self.pause_until or w.t > self.until or arrived:
                # Sample inside the glass. Clamping a long swim to the nearest
                # wall used to send several fish to exactly the same spot.
                self.goal = self._destination(max(lay.x0, self.x - 110), min(lay.x1, self.x + 110))
                self.until = w.t + r.uniform(6, 22)
                if self.pause_until:
                    self.face = 1 if self.goal[0] >= self.x else -1
                    self.pause_until = 0.
            gx, gy = self.goal
        dx, dy = gx - self.x, gy - self.y
        # Each push of the tail gives a little forward impulse, then a glide.
        pulse = 1 + .19 * math.sin(self.phase * math.tau * 2 - 1.2)
        lim = self.speed * hurry * w.pace * pulse * (1 - inspect)
        want = max(-lim, min(lim, dx * (.9 if self.held else .5)))
        if self.held and abs(dx) < .6:
            want = 0
        for x, y, rad, force in w.scares:
            sx, sy = self.x - x, (self.y - y) * 2
            far = math.hypot(sx, sy) + .1
            if far < rad:
                want += sx / far * (rad - far) * force * .5
                self.vy += sy / far * (rad - far) * force * dt * .5
        if not self.held and self.costume is None:
            for f in w.obstacles:                              # room for the others
                if f is not self:
                    ax, ay = self.x - f.x, self.y - f.y
                    nx, ny = (self.wide + f.wide) / 2 + 8, (self.h + f.h) / 2 + 3
                    if abs(ax) < nx and abs(ay) < ny:
                        k = min(1 - abs(ax) / nx, 1 - abs(ay) / ny)
                        want += math.copysign(k * 5, ax)
                        self.vy += math.copysign(k * 8, ay) * dt
        self.vx += (want - self.vx) * min(1, dt * (1.4 + hurry))
        self.vy += (max(-lim * .4, min(lim * .4, dy * .5)) - self.vy) * min(1, dt * 1.5)
        forward = self.turn * math.copysign(1, self.vx)
        self.x += self.vx * dt * (.28 + .72 * max(0, forward))
        self.y += self.vy * dt + math.sin(w.t * .8 + self.phase) * dt * .22
        lo, hi = lay.x0 + self.wide / 2, lay.x1 - self.wide / 2
        self.x = min(max(self.x, lo), max(lo, hi))
        self.y = min(max(self.y, lay.surface + w.tank.level + self.h / 2 + .6), lay.bottom - lay.sand + 1 - self.h / 2)
        if abs(self.vx) > .45:
            self.face = 1 if self.vx > 0 else -1
        rate = dt * (1.55 + .32 * hurry) * (1.55 if w.scares else 1)
        self.turn += max(-rate, min(rate, self.face * (1 - inspect) - self.turn))
        self.tail_turn += (self.turn - self.tail_turn) * (1 - math.exp(-dt / .19))
        # Lead a climb with the nose. Ease back to level as the fish coasts.
        lift = -math.tanh(self.vy * 1.25) * min(.85, self.wide / 32)
        self.pitch += (lift - self.pitch) * min(1, dt * 4)
        # A kick as the fish accelerates out of a turn, then a slower glide.
        cruise = max(self.speed, .1)
        drive = math.hypot(self.vx, 2 * self.vy) / cruise
        kick = abs(want - self.vx) / cruise + 2 * abs(self.turn - self.tail_turn)
        self.effort += (min(2.5, drive + kick) - self.effort) * min(1, dt * 4)
        self.phase += dt * (self.flap * .76 + .36 * self.effort)
        if r.random() < dt * .02:
            w.bubble(self.x + self.face * self.wide / 2, self.y)

    def draw(self, c):
        draw_fish(self.w, c, self.costume or self.kind, self.x, self.y, self.phase,
                  self.turn, self.tail_turn, self.pitch, self.effort)


def draw_fish(w, c, k, x, y, phase, turn, tail_turn, pitch, effort):
    way = round(math.sin(turn * math.pi / 2) * 32) / 32 * w.backwards
    lag = way - math.sin(tail_turn * math.pi / 2) * w.backwards
    lag = round(max(-.48, min(.48, lag)) * 24) / 24
    stroke = round(min(1.25, .5 + .5 * effort) * 4) / 4
    # Quarter cells. Keep offsets near the centre of the sprite and reuse
    # the same cached samples when facing either way.
    X, Y = round((x - k.w / 2) * 4), round((y - k.h / 2) * 4)
    sign = 1 if way >= 0 else -1
    dx, dy = sign * ((sign * X + 1) % 4 - 1), (Y + 1) % 4 - 1
    f = k.picture(phase, way, dx, dy * 2, round(pitch * 6) / 6, lag, stroke)
    x, y = (X - dx) // 4, (Y - dy) // 4
    # The same shafts of light that move through the water cross the scales.
    # Transparent fin edges pick up very little of the reflected light.
    beams = w.tank.shafts[np.clip(y + f.dy, 0, c.h - 1), np.clip(x + f.dx, 0, c.w - 1)]
    tint = np.maximum(w.light.tint, .5) * (1 + .18 * beams * f.solid)[:, None]
    c.stamp(f, x, y, tint, w.lay.water)
    if w.hats and abs(way) > .5:
        # Santa hats, in season
        col = round((k.w - 1) / 2 + dx / 4 + (k.mid - k.hat) * k.length / 4 * way)
        near = np.abs(f.dx - col) <= 1
        if near.any():
            c.text(x + col - 1, y + f.dy[near].min() - 1, "o/\\" if way > 0 else "/\\o", P.RED, clip=w.lay.water)


class Loach:
    """A kuhli loach: a banded noodle that follows its own nose. Day is for hiding, night is for the sand."""
    BAND = (P.rgb("ffab54"), P.rgb("ffda86"), P.rgb("995441"), P.rgb("995441"))
    LONG = 14

    def __init__(self, w, x):
        self.w, self.x = w, x
        self.dir = w.rng.choice((-1, 1))
        self.y = w.tank.floor_at(x) - 1.0
        self.trail = deque(((x - .5 * i * self.dir, self.y) for i in range(self.LONG * 2)), maxlen=self.LONG * 2)
        self.mode, self.until, self.phase = "crawl", 0.0, w.rng.random() * 9
        self.held = None

    def _think(self):
        w, r = self.w, self.w.rng
        k = r.random()
        if k < .04:
            self.mode, self.until = "dance", w.t + r.uniform(3, 6)       # up the glass, for no reason
        elif k < (.59 if w.light.night else .26):
            self.mode, self.until = "crawl", w.t + r.uniform(4, 12)
        else:
            self.mode, self.until = "rest", w.t + r.uniform(3, 16)
        if r.random() < .3:
            self.dir = -self.dir

    def step(self, dt):
        w, lay = self.w, self.w.lay
        self.phase += dt * 6
        if w.t > self.until and not self.held:
            self._think()
        speed = {"crawl": 4.0, "dance": 7.0, "rest": 0.0}[self.mode]
        for x, y, r, force in w.scares:
            if abs(self.x - x) < r and abs(self.y - y) * 2 < r:
                self.dir, speed, self.mode, self.until = (1 if self.x > x else -1), 15.0, "crawl", w.t + 1.5
        if self.held:
            hx, _ = self.held
            self.dir = 1 if hx > self.x else -1
            speed = 0 if abs(hx - self.x) < 1.2 else 10
        elif w.food:
            low = [f for f in w.food if f.y > lay.bottom - lay.sand - 4 and abs(f.x - self.x) < 40]
            if low:
                f = min(low, key=lambda f: abs(f.x - self.x))
                self.dir, speed = (1 if f.x > self.x else -1), 9.0
                if abs(f.x - self.x) < 2.5:
                    w.eat(f)
        if self.x < lay.x0 + 4:
            self.dir = 1
        elif self.x > lay.x1 - 5:
            self.dir = -1
        self.x += self.dir * speed * dt * w.pace
        base = w.tank.floor_at(self.x) - 1
        up = 5 + 5 * math.sin(self.phase * .33) if self.mode == "dance" and not self.held else 0
        target = base - up - (.55 + .55 * math.sin(self.phase) if speed else 0)
        self.y += (max(lay.surface + w.tank.level + 1, target) - self.y) * min(1, dt * 5)
        # Lay down a point every half column, even in a sprint. A row is
        # twice as tall. Counting frames instead makes a fast loach come apart.
        hx, hy = self.trail[0]
        dx, dy = self.x - hx, self.y - hy
        distance = math.hypot(dx, dy * 2)
        for i in range(1, int(distance * 2) + 1):
            f = i / (distance * 2)
            self.trail.appendleft((hx + f * dx, hy + f * dy))

    def draw(self, c):
        w = self.w
        pts = [(self.x, self.y), *list(self.trail)[1::2]]
        xs, ys = [round(p[0]) for p in pts], [round(p[1]) for p in pts]
        k = np.maximum(w.light.tint, .65)
        clip = w.lay.water
        for i in range(len(pts) - 1, 0, -1):
            dy, dx = ys[i - 1] - ys[i], xs[i - 1] - xs[i]
            ch = ("|" if not dx else "/" if dx * dy < 0 else "\\") if dy else "="
            if i >= self.LONG - 2 and not dy:
                ch = "~" if i == self.LONG and math.sin(self.phase) > 0 else "-"
            colour = np.float32(self.BAND[i % 4]) * k
            c.text(xs[i], ys[i], ch, colour, colour * .22, clip=clip)
        c.text(xs[0], ys[0], "o", np.float32(self.BAND[1]) * k, P.PANEL, clip=clip)
        c.text(xs[0] + self.dir, ys[0], ">" if self.dir > 0 else "<", np.float32(self.BAND[0]) * k, clip=clip)


class Shrimp:
    """Cherry shrimp: pick, pick, pick, and now and then a jump for no reason."""

    def __init__(self, w, x):
        self.w, self.x, self.y = w, x, w.tank.floor_at(x) - 2.0
        self.face, self.phase, self.until, self.walk, self.jump = w.rng.choice((-1, 1)), 0.0, 0.0, 0.0, 0.0
        self.held = None
        self.size = w.rng.random()

    def step(self, dt):
        w, r = self.w, self.w.rng
        self.phase += dt * (7 if self.walk or self.jump > 0 else 2.5)
        if self.held:
            d = self.held[0] - self.x
            self.x += max(-9 * dt, min(9 * dt, d))
            if abs(d) > .5:
                self.face = 1 if d > 0 else -1
            self.y += (self.held[1] - self.y) * min(1, dt * 4)
            return
        if any(abs(self.x - x) < rad * .7 and abs(self.y - y) < rad * .5 for x, y, rad, _ in w.scares) and self.jump <= 0:
            self.jump = 1.0
        if w.t > self.until:
            self.until = w.t + r.uniform(1, 7)
            self.walk = r.choice((0, 0, 1, 1, -1)) * r.uniform(1, 2.6)
            if self.walk:
                self.face = 1 if self.walk > 0 else -1
            if r.random() < .07:
                self.jump = 1.0
        rest = w.tank.floor_at(self.x) - 2.0
        if self.jump > 0:
            self.jump -= dt * .8
            self.x -= self.face * dt * 11             # backwards, as they do
            self.y = rest - math.sin(max(0, self.jump) * math.pi) * 5
        else:
            self.x += self.walk * dt * w.pace
            self.y += (rest - self.y) * min(1, dt * 6)
        lo, hi = w.lay.x0 + 5, w.lay.x1 - 5
        if not lo < self.x < hi:
            self.x, self.walk = min(max(self.x, lo), hi), -self.walk

    def draw(self, c):
        f = S.SHRIMP[int(self.phase) % 2]
        c.stamp(f if self.face * self.w.backwards > 0 else f.flip(), self.x - f.w / 2, self.y, self.w.light.tint * (1 if self.held else .7), self.w.lay.water)


class Snail:
    """A nerite on the glass. It has nowhere to be."""

    def __init__(self, w):
        lay = w.lay
        self.w, self.x, self.y = w, w.rng.uniform(lay.x0 + 8, lay.x1 - 8), w.rng.uniform(lay.surface + 4, lay.bottom - lay.sand - 1)
        self.face, self.vy, self.until = w.rng.choice((-1, 1)), 0.0, 0.0
        self.shy, self.held, self.hidden, self.fast = 0.0, None, False, 1.0

    def step(self, dt):
        w, lay = self.w, self.w.lay
        self.shy = max(0, self.shy - dt)
        if any(abs(self.x - x) < 14 and abs(self.y - y) < 6 for x, y, *_ in w.scares):
            self.shy = 4
        if self.shy or self.held:
            return
        if w.t > self.until:
            self.until, self.vy = w.t + w.rng.uniform(20, 60), w.rng.uniform(-.08, .08)
            if w.rng.random() < .3:
                self.face = -self.face
        self.x += self.face * .28 * dt * self.fast
        self.y = min(max(self.y + self.vy * dt, lay.surface + w.tank.level + 2), lay.bottom - lay.sand - 1)
        if not lay.x0 + 4 < self.x < lay.x1 - 5:
            self.face = 1 if self.x < lay.x0 + 5 else -1

    def draw(self, c):
        if self.hidden:
            return
        s = S.SNAIL_IN if self.shy else S.SNAIL
        c.stamp(s if self.face > 0 else s.flip(), self.x - 3, self.y, self.w.light.tint, self.w.lay.water)


class Flake:
    __slots__ = ("x", "y", "ch", "col", "ph")

    def __init__(self, x, y, rng):
        self.x, self.y, self.ph = x, y, rng.random() * 6
        self.ch, self.col = rng.choice("*,'%."), rng.choice((P.ORANGE, P.RED, P.YELLOW, P.rgb("9bd07a")))


class Bubbles:
    """All the bubbles at once. They widen on the way up and wander a little."""

    def __init__(self, w):
        self.w = w
        self._buffer = np.empty((700, 4))  # x, y, speed, phase
        self.b = self._buffer[:0]
        self.mark: list = []               # bubbles that carry a character: [x, y, char, colour]

    def add(self, x, y, speed=None):
        n = len(self.b)
        if n < len(self._buffer):
            r = self.w.nprng
            self._buffer[n] = x, y, speed or r.uniform(3.4, 7), r.uniform(0, 6)
            self.b = self._buffer[:n + 1]

    def letter(self, x, y, ch, colour=P.CYANSOFT, speed=3.0):
        self.mark.append([x, y, ch, colour, speed])

    def step(self, dt):
        top = self.w.lay.surface + self.w.tank.level + .5
        if len(self.b):
            self.b[:, 1] -= self.b[:, 2] * dt
            keep = self.b[:, 1] > top
            if not keep.all():
                live = self.b[keep]
                self.b = self._buffer[:len(live)]
                self.b[:] = live
        for m in self.mark:
            m[1] -= m[4] * dt
        self.mark = [m for m in self.mark if m[1] > top]

    def draw(self, c):
        w, lay = self.w, self.w.lay
        k = np.maximum(w.light.tint, .45)
        if len(self.b):
            b = self.b
            up = 1 - (b[:, 1] - lay.surface) / max(1, lay.bottom - lay.surface)
            xs = np.round(b[:, 0] + np.sin(b[:, 1] * .7 + b[:, 3]) * (.4 + up)).astype(int)
            size = np.clip((up * 2.6 + (b[:, 3] % 1) * 1.4).astype(int), 0, 3)
            ch = np.array([ord(x) for x in ".°oO"], np.uint32)[size]
            fg = np.float32(P.rgb("c9fff4")) * k * (.5 + .5 * np.clip(up + .3, 0, 1))[:, None]
            c.cells(xs, np.round(b[:, 1]).astype(int), ch, fg.astype(np.float32), lay.water)
        for x, y, ch, col, _ in self.mark:
            c.text(x + math.sin(y * .5) * .8, y, ch, np.float32(col) * np.maximum(k, .8), clip=lay.water)
