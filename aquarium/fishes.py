"""The bigger fish, drawn from their shapes instead of typed.

A fish is a set of sheets: the body, and fins hung from its outline, each a grid of points
with a colour. The sheets are laid on a grid finer than the characters (4 by 8 to a cell),
where the tail beats, the fins ripple and the body turns. Ink follows the outline, the
spokes of the fins and the rows of scales. The eye and mouth go on last."""
from __future__ import annotations

import math
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from . import palette as P
from .glyphs import CHARS, COVER
from .sprites import Sprite

SX, SY = 4, 8                       # samples in a cell, so a sample is square
PHASES = 32                         # pictures in one beat of the tail
TAU = math.tau
FIN, BODY, PECTORAL, THREAD = range(4)

_G = np.array([int(c, 16) for c in COVER], np.float32).reshape(len(CHARS), SY * SX) / 15


def _soften(g):
    """A stroke half a sample off is still the same stroke."""
    a = np.pad(g.reshape(-1, SY, SX), ((0, 0), (1, 1), (1, 1)))
    a = a[:, 1:-1, 1:-1] * .5 + (a[:, :-2, 1:-1] + a[:, 2:, 1:-1] + a[:, 1:-1, :-2] + a[:, 1:-1, 2:]) * .125
    return a.reshape(len(g), -1)


# The same pen draws a barbel and a long, threadlike pelvic fin.
_PEN = np.array([c in r".,'`_-|/\()" for c in CHARS])
_S = _soften(_G[_PEN])
_UNIT = _S / np.maximum(np.linalg.norm(_S, axis=1, keepdims=True), 1e-6)
_CODE = np.array([ord(c) for c in CHARS], np.uint32)[_PEN]


def rgb(s):
    return np.array(P.rgb(s), np.float32)


def curve(points, n=64, round_nose=False):
    """A smooth line through (at, height) points, as a function of 0 to 1."""
    x, y = np.array(points, float).T
    if round_nose:
        x = np.sqrt(x)
    t = np.linspace(0, 1, n)
    k = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    m = np.gradient(y, x)
    d = np.diff(y) / np.diff(x)
    for i in range(1, len(x) - 1):                 # no overshooting between points
        m[i] = 0 if d[i - 1] * d[i] <= 0 else 2 * d[i - 1] * d[i] / (d[i - 1] + d[i])
    h = x[k + 1] - x[k]
    s = (t - x[k]) / h
    v = (2 * s**3 - 3 * s**2 + 1) * y[k] + (s**3 - 2 * s**2 + s) * h * m[k] + (3 * s**2 - 2 * s**3) * y[k + 1] + (s**3 - s**2) * h * m[k + 1]
    return (lambda u: np.interp(np.sqrt(np.clip(u, 0, 1)), t, v)) if round_nose else (lambda u: np.interp(np.clip(u, 0, 1), t, v))


def mixed(a, b, k):
    k = np.clip(k, 0, 1)[..., None]
    return a * (1 - k) + b * k


def band(u, at, wide, soft=.02):
    """1 inside a stripe, 0 outside it."""
    return np.clip((wide / 2 - np.abs(u - at)) / soft + .5, 0, 1)


class Sheet:
    """Points (p, q) from 0 to 1, where each is, and what colour. `x` runs back from the nose and `y`
    down, both in lengths of the body; `a` is how solid it is."""
    __slots__ = ("a", "along", "col", "material", "ripple", "sway", "x", "y")

    def __init__(self, x, y, col, a=1.0, sway=0.0, ripple=0.0, along=None, material=FIN):
        self.x, self.y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
        self.col = np.broadcast_to(np.asarray(col, np.float32), (*self.x.shape, 3))
        self.a = np.broadcast_to(np.asarray(a, np.float32), self.x.shape)
        self.sway, self.ripple = sway, ripple      # how much it beats, and how much it waves
        self.material = material
        self.along = np.broadcast_to(np.asarray(0.0 if along is None else along, np.float32), self.x.shape)


def grid(n, m):
    return np.meshgrid(np.linspace(0, 1, n, dtype=np.float32), np.linspace(0, 1, m, dtype=np.float32), indexing="ij")


def fin(base, tip, colours, rays=9, solid=.62, n=150, m=70, bow=0.0, scallop=.10, **kw):
    """A fin between a line on the body and the line of its tips, both functions of p giving (x, y)."""
    p, q = grid(n, m)
    (x0, y0), (x1, y1) = base(p), tip(p)
    b = bow * q * (1 - q) * 4
    ray = np.abs(np.cos(p * math.pi * rays)) ** 1.6
    # Alternate raised and recessed rays. The intervening membrane is
    # translucent, with broader folds towards the free end of the fin.
    pleat = np.cos(p * math.pi * rays + .55 * np.sin(p * 8 + q * 3)) * np.sqrt(q)
    col = mixed(colours[0], colours[1], q ** 1.55) * (.48 + .73 * ray + .34 * pleat)[..., None]
    a = np.clip(solid * (.4 + .84 * ray + .31 * pleat) * (1 - .35 * q), 0, 1)
    if scallop > .24:
        # Crowntails have exposed spines with open water between them.
        reach = q * (1 - scallop * (1 - ray ** 6))
        col = mixed(col, colours[1], (reach - .52) * 4)
    else:
        reach = q - scallop * (1 - ray) * q ** 4
    return Sheet(x0 + (x1 - x0) * reach + b, y0 + (y1 - y0) * reach, col, a, along=q, **kw)


def thread(points, colour, thick=.012, **kw):
    """A feeler, a barbel, a trailing ray."""
    p, q = grid(120, 5)
    x, y = np.array(points, float).T
    t = np.linspace(0, 1, len(x))
    f = lambda v: np.interp(p, np.linspace(0, 1, 40), np.polyval(np.polyfit(t, v, min(3, len(v) - 1)), np.linspace(0, 1, 40)))
    return Sheet(f(x) + (q - .5) * thick, f(y) + (q - .5) * thick, colour, .95 - .35 * p, along=p, material=THREAD, **kw)


class Kind:
    """One fish design. Positions are in body lengths, measured back from the nose."""

    def __init__(self, length, back, belly, skin, far=(), near=(), eye=(.12, -.03, .035), iris="ffb347",
                 beat=1.0, shine=.5, above=0.0, pattern="silver", girth=.27):
        self.length = length * SX
        self.top, self.bot = curve(back, round_nose=True), curve(belly, round_nose=True)
        self.eye, self.beat, self.iris = eye, beat, rgb(iris)
        self.above, self.pattern, self.girth = above, pattern, girth
        n = int(self.length * 1.6)
        u, q = grid(n, int(n * .9))
        t, b = self.top(u), self.bot(u)
        y = -t + (t + b) * q
        v = np.where(y < 0, y / np.maximum(t, 1e-3), y / np.maximum(b, 1e-3))
        # A satin highlight along the shoulder, shade under the belly.
        light = .77 + .78 * shine * np.exp(-((v + .38) / .36) ** 2) - .21 * np.maximum(v, 0) ** 2
        if above:
            light = .74 + .72 * shine * np.exp(-(v / .55) ** 2)
        light -= .23 * np.clip((np.abs(v) - .8) * 5, 0, 1)
        body = Sheet(u, y, skin(u, v) * light[..., None], material=BODY)
        sheets = [*far, body, *near]
        x0 = min(float(s.x.min()) for s in sheets)
        x1 = max(float(s.x.max()) for s in sheets)
        self.y0 = min(float(s.y.min()) for s in sheets) - above * 1.6
        self.y1 = max(float(s.y.max()) for s in sheets) + above * 1.6
        self.mid = (x0 + x1) / 2
        self.w = 2 * math.ceil((x1 - x0) / 2 * length + 1) + 1
        # Padding is for the tips of fins during a dive. Keep it out of
        # the swimming height used for steering clear of other fish.
        self.height = math.ceil((self.y1 - self.y0) * length / 2) + 1
        self.h = self.height + 6
        self.hat = .2
        self.drawn: OrderedDict = OrderedDict()
        self._prepare(sheets)
        if not above:
            self._forehead(skin, t.max(), b.max())

    def _forehead(self, skin, back, belly):
        """A view from the glass. Wrap the head markings over both cheeks.

        The same points carry profile and frontal positions, so they can
        turn continuously without swapping sprites as the nose comes round.
        """
        self.body = np.flatnonzero(self.mat == BODY)
        u, y = self.x[self.body], self.y[self.body]
        top, bot = self.top(u), self.bot(u)
        v = y / np.maximum(.001, np.where(y < 0, top, bot))
        arc = np.sqrt(np.maximum(0, 1 - (2 * u - 1) ** 2))
        self.cheek_height = v * arc * np.where(y < 0, back, belly)
        depth = arc * np.sqrt(np.maximum(0, 1 - v * v))
        pigment = skin(.055 + .42 * (1 - depth), v)
        self.cheeks = (pigment * (.45 + .6 * depth - .17 * v)[:, None]).astype(np.float32)

    def _prepare(self, sheets):
        """Bake the overlapping sheets in drawing order. One point per fine square on
        each is enough. Keep the local direction of each ray for the pen strokes."""
        parts = []
        for s in sheets:
            # Sample a little finer than the final projection so a flexing fin stays whole.
            ix, iy = (np.rint(a * self.length * 1.45).astype(int) for a in (s.x, s.y))
            cells = (iy - iy.min()) * (np.ptp(ix) + 1) + ix - ix.min()
            keep = np.full(cells.max() + 1, -1)
            keep[cells.ravel()] = np.arange(cells.size)
            k = np.unravel_index(keep[keep >= 0], s.x.shape)
            axis = 0 if s.material == THREAD else 1
            dx, dy = np.gradient(s.x, axis=axis)[k], np.gradient(s.y, axis=axis)[k]
            # Double angles so rays pointing just above and below horizontal
            # average to a horizontal line, irrespective of which end is the base.
            angle = 2 * np.arctan2(dy, -dx)
            parts.append((s.x[k], s.y[k], s.col[k], s.a[k], s.along[k],
                          np.full_like(dx, s.sway), np.full_like(dx, s.ripple),
                          np.full_like(dx, s.material), np.cos(angle), np.sin(angle)))
        (self.x, self.y, self.col, self.a, self.along, sway, ripple,
         self.mat, self.cos2, self.sin2) = map(np.concatenate, zip(*parts))
        # Fins flex from their roots. The wave reaches the tips last.
        self.flex = ripple * self.along ** 1.4
        self.delay = self.x * 4.4 + self.along * 1.7 + self.y * 4
        if self.pattern in ("knife", "glass"):
            # A travelling wave along the long anal fin propels these two.
            ribbon = (self.mat == FIN) & (self.x < 1) & (self.y > 0)
            self.delay[ribbon] = self.x[ribbon] * 15 + self.along[ribbon]
            self.flex[ribbon] *= 1.65
        self.tail = sway * self.along
        self.rear = np.maximum(self.x - .38, 0)
        self.bend = self.beat * .038 * np.minimum(self.rear / .62, 1) ** 1.6
        # The tail tip travels on an arc about the centre of the fish.
        # Blend in the delayed heading gradually from the shoulders.
        tip = float(self.x.max())
        radius = (tip - self.mid) / (tip - .38)
        self.curve = radius * self.rear * np.minimum(self.rear / .85, 1)
        self.tangent = radius * np.where(self.rear < .85, 2 * self.rear / .85, 1)
        self.paddle = (self.mat == PECTORAL) * self.along
        self.far_fin = np.flatnonzero(self.mat == PECTORAL)
        self.samples = np.arange(len(self.x))
        # Sample locations within the character grid never change with pose.
        y, x = np.divmod(np.arange(self.w * SX * self.h * SY), self.w * SX)
        self.cell = y // SY * self.w + x // SX
        self.sub_x, self.sub_y = (x % SX + .5) / SX, (y % SY + .5) / SY
        self.sub_cell = y % SY * SX + x % SX

    def picture(self, phase, turn=1.0, ox=0, oy=0, pitch=0, lag=0, stroke=1) -> Sprite:
        """Tail phase, yaw, sample offsets, nose lift, trailing yaw and kick strength."""
        beat = round(phase * PHASES) % PHASES
        # The side-to-side sweep is visible end on. Keep it in screen space
        # across zero yaw so the tail can't jump from one side to the other.
        lag += .21 * (1 - turn * turn) ** 2 * math.sin(beat * TAU / PHASES - 5.4) * stroke
        flip = turn < 0
        if flip:
            turn, ox, lag = -turn, -ox, -lag
        lag = max(turn - 1, min(turn + 1, lag))
        key = beat, round(turn, 3), ox, oy, pitch, round(lag, 3), stroke
        s = self.drawn.get(key)
        if s is not None:
            self.drawn.move_to_end(key)
        else:
            s = self.drawn[key] = self._draw(beat / PHASES * TAU, *key[1:])
            if len(self.drawn) > 900:
                self.drawn.popitem(last=False)
        return s.flip() if flip else s

    def _draw(self, t, turn, ox, oy, pitch, lag, stroke):
        W, H, L = self.w * SX, self.h * SY, self.length
        # The head leads the turn. Body thickness remains visible when seen end on.
        front = math.sqrt(max(0, 1 - turn * turn))
        # Even a young fish needs three cells for two eyes and a mouth.
        girth = max(self.girth, 4 * SX / L)
        wide = math.hypot(turn, girth * front)
        centre = W / 2 + ox + (self.mid - .5) * turn * L
        level = 3 * SY + oy - self.y0 * L
        wave = np.sin(t - self.x * 4.4)
        flutter = np.sin(t - self.delay)
        x = (.5 - self.x) * np.where(self.mat == BODY, wide, turn)
        # The shoulders turn first. The last stretch of the spine and the
        # tail are still travelling in the old direction as the head turns.
        x += lag * self.curve
        y = self.y + self.flex * flutter
        facing = 0 if self.above else front ** 6
        if self.above:
            y += self.above * (.2 + self.x) * wave
        else:
            # A sideways sweep shortens the tail in profile. The web opens and
            # closes behind it, while the small steering fins scull twice per beat.
            x += (turn - lag) * self.beat * self.rear * (.035 + .085 * self.tail) * stroke * (1 + wave)
            y += stroke * (self.bend * wave + self.beat * self.tail * (.09 * wave + .21 * self.y * np.cos(t - self.x * 3)))
            x += self.paddle * .055 * math.cos(t * 2) * turn
            x += turn * self.flex * .6 * np.cos(t - self.delay)
            y += self.paddle * (.065 + .04 * facing) * math.sin(t * 2)
            if front:
                # The visible surface becomes the forehead. Do not let the
                # sweep of the hidden tail pull an eye out of place.
                x[self.body] += facing * ((.5 - self.x[self.body]) * wide - x[self.body])
                y[self.body] += facing * (self.cheek_height - y[self.body])
                far = self.far_fin
                spread = front ** 2 * (.36 * girth + self.paddle[far] * (.23 + .07 * math.cos(t * 2)))
                x[far] -= spread
        # Aim the nose up on an ascent, down on a dive. Leave the tail room to trail.
        X = np.floor(centre + x * L).astype(int)
        Y = np.floor(level + y * L - pitch * SY * x / self.mid).astype(int)
        # Resolve occlusion before looking up colours. Only visible samples need lighting.
        keep = np.full(H * W, -1)
        ok = (X >= SX) & (X < W - SX) & (Y >= 0) & (Y < H - SY)
        if front and not self.above:
            # Project the other fin on the opposite shoulder, behind the body.
            opposite = x[far] + 2 * spread
            fx = np.floor(centre + opposite * L).astype(int)
            fy = np.floor(level + y[far] * L - pitch * SY * opposite / self.mid).astype(int)
            inside = (fx >= SX) & (fx < W - SX) & (fy >= 0) & (fy < H - SY)
            keep[fy[inside] * W + fx[inside]] = far[inside]
        if ok.all():
            keep[Y * W + X] = self.samples
        else:
            keep[Y[ok] * W + X[ok]] = np.flatnonzero(ok)
        j = np.flatnonzero(keep >= 0)
        k = keep[j]
        s = self._ink(j, k, wave[k], flutter[k], centre, level, wide, pitch / self.mid, t, turn, lag, facing)
        self._face(s, centre, level, wide, turn, pitch / self.mid, t)
        return s

    def _face(self, s, centre, level, wide, turn, slope, t):
        """Draw eyes last. A detail near a cell boundary can fall outside the
        silhouette on a tiny fish, so snap each eye to the nearest inked cell."""
        L = self.length
        ex, ey, er = self.eye

        def mark(x, y, char, fg, bg=None):
            col = math.floor((centre + x * L) / SX)
            row = math.floor((level + y * L) / SY - slope * x)
            d = abs(s.dx - col) + 2 * abs(s.dy - row)
            i = d.argmin()
            if d[i] == 0 or bg is not None:
                s.ch[i], s.fg[i] = ord(char), fg
                if bg is not None:
                    s.fill[i], s.solid[i] = bg, 1

        if self.above:
            offset = self.above * (.2 + ex) * math.sin(t - ex * 4.4)
            for side in (-1, 1):
                mark((.5 - ex) * wide, offset + side * ey, "o", P.TEXT, self.iris)
            return

        eye = "@" if er > .05 else "O" if er * L > 1.1 else "o"
        glint = self.iris * .38 + np.float32((150, 163, 144))
        if turn <= .32:
            mark(.05 * turn, .035, "-" if math.sin(t) > .78 else "=", P.MID)
            for side in (-1, 1):
                mark(side * .32 * wide, ey, eye, glint, self.iris * .08)
        else:
            if wide * L > 30:
                mark(.205 * wide, ey, "(" if math.cos(t) > -.45 else "{", self.iris * .42 + 84)
            mark(.48 * wide, .0, ">" if math.sin(t) < .75 else "=", P.MID)
            mark((.5 - ex) * wide, ey, eye, glint, self.iris * .08)

    def _ink(self, j, k, wave, flutter, centre, level, wide, slope, t, turn, lag, facing):
        """Ink the silhouette, fin rays and scales separately. A cell is twice as tall as it is wide."""
        w, h, L = self.w, self.h, self.length
        cell = self.cell[j]
        count = np.bincount(cell, minlength=h * w)
        on = np.flatnonzero(count >= 3)
        size = count[on]

        def mean(v):
            return np.bincount(cell, v, minlength=h * w)[on] / size

        mat = self.mat[k]
        if facing:
            # Body points occupy one contiguous sheet.
            skin = mat == BODY
            pigment = self.col[k]
            pigment[skin] += facing * (self.cheeks[k[skin] - self.body[0]] - pigment[skin])
            dye = np.column_stack([mean(c) for c in pigment.T])
        else:
            dye = np.column_stack([mean(c[k]) for c in self.col.T])
        body = mean(mat == BODY) > .46
        thread = mean(mat == THREAD) > .32
        pectoral = mean(mat == PECTORAL) > .45
        ray = .5 * np.arctan2(mean(self.sin2[k]), mean(self.cos2[k]))
        tip = mean(self.along[k])
        web = mean(self.a[k])
        s = object.__new__(Sprite)
        s.w, s.h = w, h
        s.dy, s.dx = np.divmod(on, w)
        # The leading edge stays taut. Rays at the trailing edge bend in
        # the current, catching light at a slightly different angle.
        fold = tip * mean(flutter)
        if turn < 1 or lag:
            # Project the pen strokes with the spine, including a trailing
            # fin still pointing the other way half way through a turn.
            stretch = turn - lag * mean(self.tangent[k])
            ray = np.arctan2(np.sin(ray), np.cos(ray) * stretch)
        ray += .33 * fold - math.atan(slope * SY / L)
        direction = np.rint(ray * 4 / math.pi).astype(int) % 4
        ch = codes(r"-\|/")[direction]
        ch[(direction == 0) & (web > .73)] = ord("=")
        ch[(direction == 0) & (web < .52)] = ord("~")
        ch[(direction != 0) & (web < .43)] = ord(":")
        ch[(direction == 0) & (np.abs(fold) > .6)] = ord("~")
        u = ((s.dx + .5) * SX - centre) / L
        v = ((s.dy + .5 + slope * u) * SY - level) / L
        u = .5 - u / wide
        row = np.floor(v * L / SY).astype(int)
        column = np.floor(u * L / SX + .5).astype(int)
        ch[body] = _scales(self.pattern, dye, u, v, row, column)[body]
        edge, contour = _outline(count.reshape(h, w), on, mean(self.sub_x[j]), mean(self.sub_y[j]), body)
        ch[edge] = contour[edge]
        ch[pectoral] = codes(r"=\|/")[direction[pectoral]]
        if facing > .55:
            # Look straight down the nose. The flanks disappear behind the
            # cheeks and the rays of the two sculling fins mirror one another.
            cheek = body & ~edge
            ch[cheek] = np.where(v[cheek] < -.04, ord("'"), ord("."))
            ch[cheek & (u > .77)] = ord("(")
            ch[cheek & (u < .23)] = ord(")")
            angle = np.arctan2(v - .055, (.5 - u) * wide)
            ch[pectoral] = codes(r"=\|/")[np.rint(angle[pectoral] * 4 / math.pi).astype(int) % 4]
        if thread.any():
            # Match thin streamers and whiskers to the font's actual strokes.
            masks = np.zeros((h * w, SY * SX), np.float32)
            masks[cell, self.sub_cell[j]] = 1
            ch[thread] = _CODE[(masks[on[thread]] @ _UNIT.T).argmax(1)]
        s.ch = ch
        # A narrow band of reflected light travels down the shoulder. The pattern
        # is locked to the skin so scales do not crawl when a fish changes cells.
        flash = np.maximum(0, np.cos(5 * u + 3 * v - t)) ** 8 * np.exp(-((v + .09) / .13) ** 2)
        flash *= 1 - facing
        shade = 1 + mean(wave * (.04 + .1 * self.rear[k]) + .24 * flutter * (mat != BODY))
        dye *= shade[:, None]
        bright = np.where(body, 1.25 + flash * .58, .62 + web * .72 + .18 * tip)
        bright[pectoral] = 1.25
        dye[body] *= 1.1
        dye[body & (v > .04)] += np.array([12, 20, 25])
        dye[body] += flash[body, None] * np.array([30, 46, 52])
        # The crests of folds on gauzy fins pick up a cool glint from above.
        gleam = np.maximum(0, fold) ** 3 * (~body & ~thread)
        dye += gleam[:, None] * np.array([24, 34, 42])
        # Fade partial strokes after clipping so even a sunlit silver fin
        # tapers into the water instead of tracing a white line around it.
        coverage = size / (SX * SY)
        fade = np.sqrt(.16 + .84 * coverage)
        # Whiskers and streamers are thin even at their fullest.
        fade[thread] = np.maximum(.68, fade[thread])
        s.fg = (np.clip(dye * bright[:, None] + 21, 0, 255) * fade[:, None]).astype(np.float32)
        s.fill = np.clip(dye * np.where(body, .62, .46)[:, None], 0, 255).astype(np.float32)
        s.solid = np.clip((coverage - .08) * 1.18 * web, 0, 1).astype(np.float32)
        if self.pattern == "glass":
            s.solid[u > .23] *= .18
        s.glow = np.zeros(len(on), bool)
        s.filled, s._flip = True, None
        return s


def _scales(pattern, dye, u, v, row, column):
    pattern_x = (column + row) % 4
    scales = codes("):):")[pattern_x]
    scales[v < -.08] = codes(".:':")[pattern_x[v < -.08]]
    scales[v > .07] = codes(".,.'")[pattern_x[v > .07]]
    if pattern == "puffer":
        spots = (dye[:, 0] < 138) & (v < .06)
        scales = np.where(spots, ord("*"), ord("."))
    elif pattern == "cory":
        scales = np.where(v < -.045, codes("/:/|")[pattern_x], codes(">->=")[pattern_x])
    elif pattern == "betta":
        scales = np.where(v < -.04, codes("'.:~")[pattern_x], codes(")>:)")[pattern_x])
    elif pattern == "angel":
        scales = np.where(dye.max(1) < 85, ord("|"), scales)
    elif pattern == "discus":
        scales = np.where(dye[:, 0] > dye[:, 2], codes(")(()")[pattern_x], codes("~:.-")[pattern_x])
    elif pattern == "gold":
        scales = np.where(v < .07, codes(")>)>")[pattern_x], codes(".'.:")[pattern_x])
    elif pattern == "shark":
        scales = np.where(v < -.05, ord("-"), ord("."))
    elif pattern == "zebra":
        scales = np.where(dye[:, 1] > 110, ord("="), ord("-"))
    elif pattern == "knife":
        scales = np.where(dye[:, 1] > 92, ord("|"), ord("."))
    elif pattern == "glass":
        scales = np.where(np.abs(v) < .04, ord("="), np.where(v < 0, ord("\\"), ord("/")))
    scales[u < .24] = ord(".")
    return scales


def _outline(count, on, mx, my, body):
    # At the outline the centroid of the ink tells us which side faces the water.
    size = count.ravel()[on]
    # Let fin rays run to their ends. Only a sliver of fin needs a contour.
    edge = size < np.where(body, .71, .30) * SX * SY
    mx -= .5
    my -= .5
    # Neighbouring cells disambiguate a thin tip from a tall, nearly vertical edge.
    dy, dx = np.gradient(count / (SX * SY))
    mx += dx.ravel()[on] * .55
    my += dy.ravel()[on] * .55
    vertical = np.abs(mx) > np.abs(my) * 2.7
    horizontal = np.abs(my) > np.abs(mx) * 1.9
    contour = np.where(mx * my < 0, ord("\\"), ord("/"))
    contour[vertical] = np.where(mx[vertical] < 0, ord(")"), ord("("))
    contour[horizontal] = np.where(my[horizontal] > 0, ord("_"), ord("'"))
    contour[horizontal & (size > 12)] = ord("-")
    contour[horizontal & (size < 8)] = np.where(my[horizontal & (size < 8)] > 0, ord("."), ord("`"))
    contour[vertical & (size > 15)] = ord("|")
    return edge, contour


@lru_cache(None)
def codes(chars):
    return np.array(list(map(ord, chars)), np.uint32)


# ---------------------------------------------------------------- the kinds

def edge(f, u0, u1, sign, inset=.02):
    """A stretch of the outline, for hanging a fin from."""
    return lambda p: (u0 + (u1 - u0) * p, sign * (f(u0 + (u1 - u0) * p) - inset))


def through(points):
    """A line through (x, y) points."""
    x, y = np.array(points, float).T
    t = np.linspace(0, 1, len(x))
    fx, fy = curve(np.column_stack([t, x])), curve(np.column_stack([t, y]))
    return lambda p: (fx(p), fy(p))


def scales(u, v, across, down, depth=.16):
    """Rows of scales, as light and shade."""
    a = u * across + (np.floor(v * down) % 2) * .5
    return 1 - depth + depth * 2 * np.clip(1 - np.hypot(a % 1 - .3, (v * down) % 1 - .5) * 1.5, 0, 1)


def angelfish(length, body, bars, fins, patches=None, crown=None):
    back = [(0, 0), (.04, .055), (.14, .17), (.3, .34), (.46, .42), (.62, .39), (.8, .22), (.92, .1), (1, .085)]
    belly = [(0, 0), (.04, .05), (.14, .16), (.3, .33), (.48, .42), (.64, .38), (.8, .22), (.92, .1), (1, .085)]
    top, bot = curve(back, round_nose=True), curve(belly, round_nose=True)
    body, bars, f0, f1 = rgb(body), rgb(bars), rgb(fins[0]), rgb(fins[1])

    def marks(u, v, x):
        k = np.maximum.reduce([band(x, .135, .05, .02), band(x, .43, .085, .03), band(x, .72, .11, .035), band(x, .985, .05, .02)])
        return k * (patches is None)

    def skin(u, v):
        c = mixed(body, body * np.float32((1.0, .93, .78)), np.clip(-v, 0, 1))
        if crown is not None:
            c = mixed(c, rgb(crown), np.clip((.34 - u) * 5, 0, 1) * np.clip(-v * 2.2, 0, 1))
        if patches is not None:
            for x, y, r, col in patches:
                d = np.hypot(u - x, (v - y) * .42)
                c = mixed(c, rgb(col), (r - d) / .025 + .5 + .4 * np.sin(u * 40) * np.sin(v * 9))
        c = c * scales(u, v, 15, 5)[..., None]
        return mixed(c, bars, marks(u, v, u) * .92)

    def high(sign, f):
        s = fin(edge(f, .34, .93, sign), through([(.62, sign * .56), (.86, sign * .86), (1.12, sign * 1.02), (1.02, sign * .66), (1.0, sign * .3), (1.0, sign * .14)]),
                (f0, f1), rays=9, solid=.8, ripple=.022, bow=.05)
        if patches is None:
            s.col = mixed(s.col, bars * (.7 + .3 * s.along[..., None]), np.maximum(band(s.x, .78, .13, .04), band(s.x, .47, .08, .03)) * .85)
        return s
    tail = fin(lambda p: (.97 + 0 * p, -.085 + .17 * p), through([(1.46, -.37), (1.32, -.2), (1.26, 0), (1.32, .2), (1.46, .37)]), (f0, f1), rays=7, solid=.75, sway=.7, ripple=.015)
    feel = [thread([(.33, .3), (.375 + d, .62), (.525 + d, .9), (.66 + d, 1.1)], f1 * 1.1, .016, ripple=.047) for d in (0, .115)]
    pect = fin(lambda p: (.33 + 0 * p, .02 + .1 * p), through([(.47, .0), (.52, .09), (.44, .19)]), (f1, f1 * 1.1), rays=4, solid=.5, ripple=.03, material=PECTORAL)
    return Kind(length, back, belly, skin, [feel[1], high(-1, top), high(1, bot), tail], [feel[0], pect], eye=(.135, -.04, .034), iris="ff8a3d", pattern="angel", girth=.22, beat=.8, shine=.6)


# Tail, base colour, scale sheen, fin root, edge, markings. The names double as
# commands. Only the fish actually in the water need a mesh and a frame cache.
BETTAS = {
    "halfmoon":  ("Orchid halfmoon", "2a3ea6", "45f9ff", "4744ff", "ff429a"),
    "veil":      ("Scarlet veiltail", "8e1526", "ff7a5c", "d51933", "ff9b42"),
    "crown":     ("Copper crowntail", "163b48", "78fff1", "119791", "ffad63"),
    "double":    ("Frost doubletail", "352783", "89caff", "355aed", "e9ffff"),
    "plakat":    ("Koi plakat", "f6ebc9", "fffadf", "ff613d", "ffe0ac"),
    "dumbo":     ("Lavender elephant ear", "672b92", "ff85be", "8142c0", "eef1ff"),
    "delta":     ("Mustard gas super delta", "0a4567", "44efd8", "ff9c24", "ffe370"),
    "spade":     ("Jade spadetail", "12353e", "43ffd0", "00a578", "b4ff88"),
    "rose":      ("Cherry rosetail", "b12b58", "ffb19b", "f16b77", "ffd8ea"),
    "samurai":   ("Black samurai", "162233", "354862", "142840", "d4f0ff"),
}


def betta(length, style="halfmoon"):
    _, base, gleam, root, rim = BETTAS[style]
    body, sheen, f0, f1 = map(rgb, (base, gleam, root, rim))
    back = [(0, 0), (.05, .05), (.18, .115), (.4, .15), (.7, .13), (1, .1)]
    belly = [(0, 0), (.05, .045), (.2, .11), (.42, .145), (.7, .125), (1, .1)]
    top, bot = curve(back, round_nose=True), curve(belly, round_nose=True)

    def skin(u, v):
        fleck = np.sin(23 * u + 3 * v) * np.cos(5 * v - 7 * u)
        c = mixed(body, sheen, scales(u, v, 19, 4, .5) * np.clip((u - .1) * 4, 0, 1) - .25)
        if style == "plakat":
            c = mixed(c, rgb("ff4321"), fleck * 2 + .45)
            c = mixed(c, rgb("1d213c"), (-fleck - .32) * 6)
        if style == "samurai":
            c = mixed(c, f1, (.36 - u - .24 * v + .12 * fleck) * 15)
        if style == "spade":
            c *= scales(u, v, 12, 2, .48)[..., None]
        return mixed(c, body * .55, (.16 - u) * 9)

    short = style in ("plakat", "samurai")
    crown = style == "crown"
    lace = .59 if crown else .22 if style == "rose" else .09
    drop = .53 if style == "plakat" else .72 if style in ("spade", "samurai") else 1
    waves = .025 if short else .085 if style in ("veil", "rose") else .056
    fan = [(1.09, -.48), (1.43, -.58), (1.8, -.37), (1.9, .06), (1.8, .43), (1.48, .62), (1.09, .56)]
    if style == "samurai":
        fan = [(1.13, -.32), (1.55, -.42), (1.63, -.25), (1.62, .24), (1.53, .4), (1.1, .33)]
    elif style == "plakat":
        fan = [(1.13, -.24), (1.4, -.28), (1.55, -.1), (1.53, .18), (1.36, .29), (1.13, .22)]
    elif style == "veil":
        fan = [(1.22, -.16), (1.62, -.09), (1.93, .26), (2.03, .62), (1.67, .56), (1.35, .51), (1.14, .36)]
    elif style == "double":
        fan = [(1.11, -.5), (1.6, -.62), (1.91, -.35), (1.33, .01), (1.91, .38), (1.55, .63), (1.09, .47)]
    elif style == "delta":
        fan = [(1.84, -.64), (1.92, -.33), (1.96, .04), (1.92, .34), (1.84, .65)]
    elif style == "spade":
        fan = [(1.44, -.3), (1.68, -.21), (2.03, .06), (1.68, .32), (1.44, .36)]
    elif style == "rose":
        fan = [(1.1, -.51), (1.52, -.67), (1.62, -.48), (1.92, -.4), (1.81, -.13),
               (2.02, .04), (1.81, .18), (1.94, .43), (1.65, .51), (1.54, .74), (1.08, .51)]
    elif style == "dumbo":
        fan = [(1.25, -.38), (1.65, -.4), (1.78, .06), (1.65, .46), (1.25, .43)]
    tail = fin(lambda p: (.95 + 0 * p, -.1 + .2 * p), through(fan), (f0, f1), rays=7 if crown else 10,
               solid=.88, sway=.42 if short else .64, ripple=waves, n=240, m=105, scallop=lace)
    dors = fin(edge(top, .47, .89, -1), through([(.58, -.36 * drop), (.83, -.55 * drop),
               (1.22, -.48 * drop), (1.08, -.2 * drop)]), (f0, f1), rays=7, solid=.8,
               ripple=waves * .7, scallop=lace)
    anal = fin(edge(bot, .32, .98, 1), through([(.43, .38 * drop), (.63, .5 * drop),
               (.9, .64 * drop), (1.17, .68 * drop), (1.04, .29 * drop)]), (f0, f1),
               rays=10, solid=.82, ripple=waves * .8, scallop=lace)
    for web in (tail, dors, anal):
        if style in ("delta", "double", "dumbo"):
            web.col = mixed(web.col, body * .77, band(web.along, .76, .105, .045))
        elif style == "plakat":
            blot = np.sin(web.x * 21 + web.y * 8) * np.cos(web.y * 27)
            web.col = mixed(web.col, rgb("263255"), (blot - .34) * 4)
        elif style == "samurai":
            web.col = mixed(web.col, body, (.9 - web.along) * 6)
        elif style == "rose":
            web.col = mixed(web.col, body * .9, band(web.along, .66, .14, .07))
    vent = [thread([(.27, .1), (.28 + d, .29 * drop), (.45 + d, .61 * drop)], f1, .03, ripple=.055)
            for d in (0, .095)]
    ear = [(.44, -.23), (.67, -.14), (.68, .1), (.52, .28), (.37, .26)] if style == "dumbo" else [(.4, -.03), (.45, .06), (.38, .13)]
    pect = fin(lambda p: (.27 + 0 * p, .0 + .06 * p), through(ear), (sheen, f1), rays=5,
               solid=.7, ripple=.07 if style == "dumbo" else .03, material=PECTORAL)
    return Kind(length, back, belly, skin, [vent[1], tail, dors, anal], [vent[0], pect],
                eye=(.105, -.03, .027), iris="e9d27a", pattern="betta", girth=.23, beat=.94, shine=.55)


def gourami(length, body, stripe, fins, throat=None, stripes=0):
    back = [(0, .0), (.05, .06), (.2, .17), (.42, .235), (.65, .2), (.86, .1), (1, .07)]
    belly = [(0, 0), (.05, .055), (.2, .17), (.42, .25), (.65, .215), (.86, .105), (1, .07)]
    top, bot = curve(back, round_nose=True), curve(belly, round_nose=True)
    body, stripe, f0, f1 = rgb(body), rgb(stripe), rgb(fins[0]), rgb(fins[1])

    def skin(u, v):
        c = body * scales(u, v, 17, 5, .2)[..., None]
        if stripes:
            c = mixed(c, stripe, band(((u * 1.0 + v * .06) * stripes) % 1, .5, .5, .16) * np.clip((u - .2) * 6, 0, 1))
        else:
            c = mixed(c, stripe, band(v, .05, .3, .2) * np.clip((u - .12) * 5, 0, 1) * .55)
        if throat:
            c = mixed(c, rgb(throat), np.clip((.44 - u) * 5, 0, 1) * np.clip(v * 2.6 - .2, 0, 1))
        return c
    dors = fin(edge(top, .34, .84, -1), through([(.44, -.31), (.62, -.37), (.84, -.38), (.99, -.32), (.95, -.18)]), (f0, f1), rays=11, solid=.8, ripple=.012)
    anal = fin(edge(bot, .32, .86, 1), through([(.4, .32), (.62, .38), (.86, .39), (1.0, .33), (.96, .18)]), (f0, f1), rays=11, solid=.8, ripple=.012)
    tail = fin(lambda p: (.97 + 0 * p, -.07 + .14 * p), through([(1.28, -.26), (1.47, -.18), (1.41, 0), (1.47, .18), (1.28, .26)]), (f0, f1), rays=8, solid=.78, sway=.8)
    feel = [thread([(.27, .19), (.36 + d, .36), (.52 + d, .47), (.75 + d, .57)], f1 * 1.1, .016, ripple=.042) for d in (0, .10)]
    pect = fin(lambda p: (.3 + 0 * p, .0 + .07 * p), through([(.44, -.04), (.49, .05), (.42, .14)]), (f1, f1 * 1.1), rays=4, solid=.5, ripple=.03, material=PECTORAL)
    return Kind(length, back, belly, skin, [feel[1], dors, anal, tail], [feel[0], pect], eye=(.125, -.03, .031), iris="ff6a3a", beat=1.0, shine=.6)


def corydoras(length, body, belly_c, mark, panda=False):
    back = [(0, 0), (.04, .07), (.14, .17), (.32, .25), (.46, .24), (.7, .15), (.9, .095), (1, .085)]
    belly = [(0, 0), (.03, .05), (.12, .085), (.35, .1), (.6, .095), (.85, .075), (1, .07)]
    top = curve(back, round_nose=True)
    body, pale, mark = rgb(body), rgb(belly_c), rgb(mark)
    f0, f1 = (pale, pale * .8) if panda else (body * .9, body * .7)

    def skin(u, v):
        c = mixed(body, pale, np.clip((v + .1) * 1.4, 0, 1))
        plate = np.clip(np.cos((u * 15 + np.abs(v) * 1.1) * TAU) * .5 + .5, 0, 1) ** 2       # two rows of armour
        c = c * (1 - .34 * plate * (u > .27) - .2 * band(v, -.05, .1, .05) * (u > .27))[..., None]
        if panda:
            k = np.maximum.reduce([band(u, .13, .13, .03) * (v < .55), band(u, .4, .12, .04) * (v < -.45), band(u, .93, .13, .03)])
        else:
            k = band(v, -.3, .5, .25) * np.clip((u - .16) * 5, 0, 1) * .5
        return mixed(c, mark, k)
    dors = fin(edge(top, .33, .56, -1), through([(.42, -.52), (.56, -.44), (.63, -.27)]), (mark if panda else f0, f1), rays=5, solid=.85)
    adip = fin(edge(top, .78, .86, -1), through([(.88, -.2), (.9, -.17)]), (f0, f1), rays=2, solid=.8)
    tail = fin(lambda p: (.97 + 0 * p, -.085 + .155 * p), through([(1.44, -.27), (1.29, -.1), (1.2, -.01), (1.29, .1), (1.44, .21)]), (f0, f1), rays=7, solid=.8, sway=.9)
    pelv = fin(lambda p: (.42 + .08 * p, .09 + 0 * p), through([(.5, .2), (.6, .17)]), (f0, f1), rays=3, solid=.75)
    anal = fin(lambda p: (.7 + .1 * p, .08 + 0 * p), through([(.8, .18), (.88, .14)]), (f0, f1), rays=3, solid=.75)
    pect = fin(lambda p: (.24 + .06 * p, .07 + 0 * p), through([(.4, .19), (.46, .13)]), (f1, f0), rays=3, solid=.85, ripple=.02, material=PECTORAL)
    barb = [thread([(.03, .05), (-.01 - d, .11), (-.11 - d, .14 - d)], pale, .02, ripple=.02) for d in (0, .045)]
    return Kind(length, back, belly, skin, [barb[1], dors, adip, tail, pelv, anal], [pect, barb[0]], eye=(.135, -.075, .032), iris="d8c27a", pattern="cory", beat=1.1, shine=.5)


def puffer(length, puffed=False):
    if puffed:
        back = belly = [(0, 0), (.05, .16), (.2, .34), (.45, .45), (.7, .36), (.88, .14), (1, .09)]
    else:
        back = [(0, 0), (.05, .1), (.2, .2), (.42, .24), (.66, .2), (.88, .105), (1, .085)]
        belly = [(0, 0), (.05, .08), (.2, .19), (.42, .27), (.62, .23), (.84, .1), (1, .08)]
    top, bot = curve(back, round_nose=True), curve(belly, round_nose=True)
    lime, dark, white = rgb("c9d64a"), rgb("33521f"), rgb("f6f2d8")
    spots = [(.3, -.55, .06), (.47, -.72, .055), (.62, -.4, .07), (.45, -.18, .075), (.29, -.1, .045), (.77, -.5, .05), (.63, .12, .055), (.82, -.02, .05), (.5, .33, .045), (.93, -.3, .035)]

    def skin(u, v):
        c = mixed(lime, white, np.clip(v * 1.9 - .15, 0, 1))
        for x, y, r in spots:
            c = mixed(c, dark, (r - np.hypot(u - x, (v - y) * .24)) / .018 + .5)
        return c
    f0, f1 = lime * .9, lime * .75
    dors = fin(edge(top, .7, .82, -1), through([(.82, -.32), (.95, -.24)]), (f0, f1), rays=4, solid=.7, ripple=.04)
    anal = fin(edge(bot, .7, .82, 1), through([(.82, .3), (.95, .22)]), (f0, f1), rays=4, solid=.7, ripple=.04)
    tail = fin(lambda p: (.97 + 0 * p, -.08 + .16 * p), through([(1.24, -.16), (1.3, 0), (1.24, .16)]), (f0, f1), rays=5, solid=.8, sway=1.0)
    pect = fin(lambda p: (.36 + 0 * p, .0 + .09 * p), through([(.49, -.04), (.54, .06), (.48, .16)]), (f1, f0), rays=4, solid=.7, ripple=.06, material=PECTORAL)
    far = [dors, anal, tail]
    if puffed:
        a = np.linspace(.12, .88, 11)
        far += [thread([(x, s * f(x) * .9), (x + (x - .5) * .2, s * (f(x) + .13))], white, .02) for s, f in ((-1, top), (1, bot)) for x in a]
    return Kind(length, back, belly, skin, far, [pect], eye=(.15, -.06, .062), iris="7fe3ff", pattern="puffer", girth=.48 if not puffed else .78, beat=.8, shine=.6)


def koi(length, ground, patches):
    """From above, the way a pond shows them."""
    side = [(0, 0), (.03, .05), (.1, .088), (.26, .118), (.45, .112), (.7, .072), (.9, .036), (1, .03)]
    ground = rgb(ground)

    def skin(u, v):
        c = ground * scales(u, v, 26, 4, .12)[..., None]
        for x, y, r, col in patches:
            d = np.hypot(u - x, (v - y) * .1)
            c = mixed(c, rgb(col), (r - d) / .02 + .5 + .5 * np.sin(u * 47 + y) * np.sin(v * 5 + x * 9))
        return mixed(c, c * .6, band(v, 0, .09, .05) * np.clip((u - .3) * 9, 0, 1) * np.clip((.8 - u) * 9, 0, 1))
    pale = np.float32((236, 232, 222))
    pects = [fin(lambda p, s=s: (.17 + .06 * p, s * (.09 + 0 * p)), through([(.23, s * .25), (.33, s * .3), (.4, s * .21)]), (ground, pale), rays=5, solid=.7, ripple=.02) for s in (-1, 1)]
    pelv = [fin(lambda p, s=s: (.52 + .05 * p, s * (.09 + 0 * p)), through([(.59, s * .17), (.67, s * .15)]), (ground, pale), rays=3, solid=.6) for s in (-1, 1)]
    tail = fin(lambda p: (.98 + 0 * p, -.028 + .056 * p), through([(1.32, -.13), (1.2, -.03), (1.2, .03), (1.32, .13)]), (ground, pale), rays=7, solid=.75, ripple=.02)
    return Kind(length, side, side, skin, [*pects, *pelv, tail], [], eye=(.075, -.062, .013), iris="1a1a1a", shine=.5, above=.05)


KOI = (("f6f0e4", [(.13, 0, .06, "ff5a1f"), (.36, .2, .1, "ff4a16"), (.62, -.3, .09, "ff5a1f"), (.86, .2, .06, "ff6a2a")]),
       ("f1a62c", [(.3, -.4, .06, "ffc65a"), (.55, .3, .07, "ffd27a")]),
       ("f2ece0", [(.12, .1, .05, "ff5a1f"), (.3, -.5, .06, "1b1f24"), (.42, .3, .09, "ff4a16"), (.6, .7, .05, "1b1f24"), (.72, -.2, .07, "ff5a1f"), (.9, .1, .04, "1b1f24")]))


def shelf(k: float, resident="halfmoon") -> dict[str, list[Kind]]:
    """Every kind, in the colours it comes in, at `k` of full size."""
    return {
        "angel": [angelfish(17 * k, "d6dde0", "1c2226", ("9fb0b6", "dfe9ec"), crown="e0a94c"),
                  angelfish(16 * k, "f4efe2", "20262a", ("e9e2d0", "ffd9a0"), crown="ff8a2b",
                            patches=[(.34, -.62, .1, "ff7a1f"), (.62, .1, .1, "1d2327"), (.48, .75, .08, "1d2327"), (.8, -.4, .06, "ff9a3d"), (.2, .3, .05, "1d2327")])],
        "betta": [betta(15 * k, resident)],
        "gourami": [gourami(15 * k, "f0a02e", "ffd27a", ("e8791f", "ffc24a"), throat="7a4a3a"),
                    gourami(15 * k, "5fc4e8", "e0462c", ("4fb3dd", "ff7d4a"), stripes=8)],
        "cory": [corydoras(16 * k, "a98352", "e9d6b0", "2f6b5a"), corydoras(15 * k, "e8c9a6", "fff0dc", "14181b", panda=True)],
        "puffer": [puffer(10 * k)],
        "puffed": [puffer(11 * k, True)],
    }
