"""The bigger fish, drawn from their shapes instead of typed.

A fish is a set of sheets: the body, and fins hung from its outline, each a grid of points
with a colour. The sheets are laid on a grid finer than the characters (4 by 8 to a cell),
where the tail beats, the fins ripple and the body turns, and then every cell takes the
character whose own shape is nearest to what is in it."""
from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from . import palette as P
from .glyphs import CHARS, COVER
from .sprites import Sprite

SX, SY = 4, 8                       # samples in a cell, so a sample is square
PHASES = 12                         # pictures in one beat of the tail
TAU = math.tau

_G = np.array([int(c, 16) for c in COVER], np.float32).reshape(len(CHARS), SY * SX) / 15


def _soften(g):
    """A stroke half a sample off is still the same stroke."""
    a = np.pad(g.reshape(-1, SY, SX), ((0, 0), (1, 1), (1, 1)))
    a = a[:, 1:-1, 1:-1] * .5 + (a[:, :-2, 1:-1] + a[:, 2:, 1:-1] + a[:, 1:-1, :-2] + a[:, 1:-1, 2:]) * .125
    return a.reshape(len(g), -1)


_S = _soften(_G)
_UNIT = _S / np.maximum(np.linalg.norm(_S, axis=1, keepdims=True), 1e-6)
_MEAN = _G.mean(1)
_DENSE = float(_MEAN.max())
_CODE = np.array([ord(c) for c in CHARS], np.uint32)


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
    __slots__ = ("x", "y", "col", "a", "sway", "ripple", "along", "body")

    def __init__(self, x, y, col, a=1.0, sway=0.0, ripple=0.0, along=None, body=.5):
        self.x, self.y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
        self.col = np.broadcast_to(np.asarray(col, np.float32), (*self.x.shape, 3))
        self.a = np.broadcast_to(np.asarray(a, np.float32), self.x.shape)
        self.sway, self.ripple = sway, ripple      # how much it beats, and how much it waves
        self.body = body                           # how much it hides what is behind the fish
        self.along = np.broadcast_to(np.asarray(0.0 if along is None else along, np.float32), self.x.shape)


def grid(n, m):
    return np.meshgrid(np.linspace(0, 1, n, dtype=np.float32), np.linspace(0, 1, m, dtype=np.float32), indexing="ij")


def fin(base, tip, colours, rays=9, solid=.62, n=150, m=70, bow=0.0, **kw):
    """A fin between a line on the body and the line of its tips, both functions of p giving (x, y)."""
    p, q = grid(n, m)
    (x0, y0), (x1, y1) = base(p), tip(p)
    b = bow * q * (1 - q) * 4
    ray = np.abs(np.cos(p * math.pi * rays)) ** 1.6
    edge = np.clip((q - .86) / .1, 0, 1)
    col = mixed(colours[0], colours[1], q ** 1.2) * (.62 + .5 * ray + .18 * edge)[..., None]
    a = np.clip(solid * (.5 + .7 * ray) * (1 - .35 * q) + .35 * edge, 0, 1)
    return Sheet(x0 + (x1 - x0) * q + b, y0 + (y1 - y0) * q, col, a, along=q, **kw)


def thread(points, colour, thick=.012, **kw):
    """A feeler, a barbel, a trailing ray."""
    p, q = grid(120, 5)
    x, y = np.array(points, float).T
    t = np.linspace(0, 1, len(x))
    f = lambda v: np.interp(p, np.linspace(0, 1, 40), np.polyval(np.polyfit(t, v, min(3, len(v) - 1)), np.linspace(0, 1, 40)))
    return Sheet(f(x) + (q - .5) * thick, f(y) + (q - .5) * thick, colour, .95 - .35 * p, along=p, **kw)


class Kind:
    """One sort of fish: its sheets, how long its body is in cells, and the pictures already drawn."""

    def __init__(self, length, back, belly, skin, far=(), near=(), eye=(.12, -.03, .035), iris="ffb347", beat=1.0, shine=.5, above=0.0):
        self.length = length * SX
        self.top, self.bot = curve(back, round_nose=True), curve(belly, round_nose=True)
        self.eye, self.beat, self.iris = eye, beat, rgb(iris)
        self.above = above                                         # seen from above, it bends across the picture
        n = int(self.length * 1.4)
        u, q = grid(n, int(n * .9))
        t, b = self.top(u), self.bot(u)
        y = -t + (t + b) * q
        v = np.where(y < 0, y / np.maximum(t, 1e-3), y / np.maximum(b, 1e-3))      # -1 the back, 0 the middle, 1 the belly
        # round: lit from above, dark round the edge
        light = .74 + .45 * np.exp(-((v + .42) / .36) ** 2) * shine * 1.6 - .26 * np.clip(v, 0, 1) ** 2 - .3 * np.clip(np.abs(v) - .82, 0, 1) / .18
        col = skin(u, v) * light[..., None]
        ex, ey, er = eye
        if above:
            light = .72 + .5 * np.exp(-(v / .5) ** 2) * shine * 1.4 - .3 * np.clip(np.abs(v) - .75, 0, 1) / .25
            col = skin(u, v) * light[..., None]
        gill = 0 * u if above else band(np.hypot((u - ex + .04), (y - .01) * .8), ex + .13, .012, .008) * (u > ex) * (np.abs(v) < .75)
        col = col * (1 - .45 * gill[..., None])
        self.sheets = [*far, Sheet(u, y, col, body=1.0), *near, *self._eye(ex, ey, er, rgb(iris))]
        if above:
            self.sheets += self._eye(ex, -ey, er, rgb(iris))
        x0 = min(float(s.x.min()) for s in self.sheets)
        x1 = max(float(s.x.max()) for s in self.sheets)
        self.y0, self.y1 = min(float(s.y.min()) for s in self.sheets), max(float(s.y.max()) for s in self.sheets)
        self.mid = (x0 + x1) / 2                                   # the picture turns about its own middle
        self.y0, self.y1 = self.y0 - above * 1.6, self.y1 + above * 1.6
        self.w = 2 * math.ceil((x1 - x0) / 2 * self.length / SX + 1) + 1
        self.h = math.ceil((self.y1 - self.y0) * self.length / SY) + 3
        self.hat = .2                                              # where one would sit
        self.drawn: OrderedDict = OrderedDict()

    @staticmethod
    def _eye(x, y, r, iris):
        a, b = grid(40, 16)
        disc = lambda k, c, dx=0.0, dy=0.0: Sheet(x + dx + np.cos(a * TAU) * b * r * k, y + dy + np.sin(a * TAU) * b * r * k, c, body=1.0)
        return [disc(1.35, iris * .35), disc(1.1, iris), disc(.62, np.float32((4, 6, 8))), disc(.24, np.float32((255, 255, 255)), -r * .3, -r * .35)]

    def picture(self, phase, turn=1.0, ox=0, oy=0) -> Sprite:
        """It at a moment of its beat; `turn` from 1 (facing right) to -1; ox, oy in samples."""
        key = int(phase * PHASES) % PHASES, round(turn, 2), ox, oy
        s = self.drawn.get(key)
        if s is None:
            s = self.drawn[key] = self._draw(key[0] / PHASES * TAU, *key[1:])
            if len(self.drawn) > 900:
                self.drawn.popitem(last=False)
        return s

    def _draw(self, t, turn, ox, oy):
        W, H, L = self.w * SX, self.h * SY, self.length
        cov, img, hide = np.zeros(W * H, np.float32), np.zeros((W * H, 3), np.float32), np.zeros(W * H, np.float32)
        for s in self.sheets:
            x, y, shade = s.x - self.mid, s.y, 1.0
            back = np.clip(s.x - .35, 0, None)
            if self.above:
                y = y + self.above * (.25 + np.clip(s.x, 0, 1.5)) * np.sin(t - s.x * 4.6)
                back = back * 0
            # the beat runs down the body and out of the page: seen from the side the tail shortens and darkens
            wave = np.sin(t - s.x * 4.2)
            x = x - back * (.10 * self.beat) * (1 - np.cos(t - s.x * 3.0)) * (.5 + s.sway)
            shade = 1 + .16 * wave * np.clip(s.x, 0, 1.4)
            if s.ripple:
                y = y + s.ripple * s.along ** 1.5 * np.sin(t + s.x * 7 - s.along * 3)
                x = x + s.ripple * .6 * s.along * np.cos(t + s.y * 6)
            X = np.floor(W / 2 - x * L * turn + ox).astype(np.int32).ravel()       # the nose is on the right
            Y = np.floor((y - self.y0) * L + 1.5 * SY + oy - SY / 2).astype(np.int32).ravel()
            ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            i = Y[ok] * W + X[ok]
            a = s.a.ravel()[ok]
            img[i] = img[i] * (1 - a[:, None]) + (s.col * np.asarray(shade)[..., None] if np.ndim(shade) else s.col).reshape(-1, 3)[ok] * a[:, None]
            cov[i] = cov[i] + (1 - cov[i]) * a
            hide[i] = np.maximum(hide[i], a * s.body)
        s = as_cells(cov.reshape(H, W), img.reshape(H, W, 3), hide.reshape(H, W))
        ex, ey, er = self.eye
        x, y = int((W / 2 - (ex - self.mid) * L * turn + ox) // SX), int(((ey - self.y0) * L + SY + oy) // SY)
        at = np.nonzero((s.dx == x) & (s.dy == y))[0]
        if len(at) and abs(turn) > .3 and not self.above:                             # an eye is an eye, not whatever is nearest
            s.ch[at], s.fg[at], s.fill[at], s.solid[at] = ord("@" if er * L > 1.9 else "O" if er * L > 1.2 else "o"), (250, 250, 240), self.iris * .22, 1
        return s


def as_cells(cov, img, hide, fill=.7) -> Sprite:
    """The nearest characters. `img` is colour times coverage."""
    H, W = cov.shape
    h, w = H // SY, W // SX
    cut = lambda a: a.reshape(h, SY, w, SX, -1).transpose(0, 2, 1, 3, 4).reshape(h * w, SY * SX, -1)
    c, rgbs, hide = cut(cov)[..., 0], cut(img), cut(hide)[..., 0].mean(1)
    much = c.mean(1)
    on = np.nonzero(much > .05)[0]
    c, rgbs, much, hide = c[on], rgbs[on], much[on], hide[on]
    lum = rgbs.max(2)
    peak = np.maximum(lum.max(1, keepdims=True), 1)
    t = lum / peak
    t = np.clip((t - .12) * 1.14, 0, 1) ** 1.35                                # what there is to see, with more contrast
    unit = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    want = np.clip(t.mean(1) * (.35 + .65 * np.clip(peak[:, 0] / 210, 0, 1)), 0, 1) * _DENSE
    cost = 1 - unit @ _UNIT.T + 5.0 * (want[:, None] - _MEAN[None]) ** 2
    pick = cost.argmin(1)
    k = np.maximum(c.sum(1, keepdims=True), 1e-3)
    mean = rgbs.sum(1) / k
    s = object.__new__(Sprite)
    s.w, s.h = w, h
    s.dy, s.dx = on // w, on % w
    s.ch = _CODE[pick]
    s.fg = np.clip(mean * (1.5 - .1 * hide[:, None]) + 14, 0, 255).astype(np.float32)
    s.fill = (mean * fill).astype(np.float32)
    s.solid = np.clip(hide * 1.1 - .06, 0, 1).astype(np.float32)
    s.glow = np.zeros(len(on), bool)
    s.filled, s._flip = True, None
    return s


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
    tail = fin(lambda p: (.97 + 0 * p, -.085 + .17 * p), through([(1.36, -.3), (1.24, -.17), (1.2, 0), (1.24, .17), (1.36, .3)]), (f0, f1), rays=7, solid=.75, sway=.7, ripple=.015)
    feel = [thread([(.33, .3), (.42, .62), (.6, .9), (.74 + d, 1.1)], f1 * 1.1, .016, ripple=.03) for d in (0, .09)]
    pect = fin(lambda p: (.33 + 0 * p, .02 + .1 * p), through([(.47, .0), (.52, .09), (.44, .19)]), (f1, f1 * 1.1), rays=4, solid=.5, ripple=.03)
    return Kind(length, back, belly, skin, [feel[1], high(-1, top), high(1, bot), tail], [feel[0], pect], eye=(.135, -.035, .034), iris="ff8a3d", beat=.8, shine=.6)


def betta(length, body, sheen, fins):
    back = [(0, 0), (.05, .05), (.18, .115), (.4, .15), (.7, .13), (1, .1)]
    belly = [(0, 0), (.05, .045), (.2, .11), (.42, .145), (.7, .125), (1, .1)]
    top, bot = curve(back, round_nose=True), curve(belly, round_nose=True)
    body, sheen, f0, f1 = rgb(body), rgb(sheen), rgb(fins[0]), rgb(fins[1])

    def skin(u, v):
        c = mixed(body, sheen, scales(u, v, 19, 4, .5) * np.clip((u - .1) * 4, 0, 1) - .25)
        return mixed(c, body * .55, np.clip((.16 - u) * 9, 0, 1))
    tail = fin(lambda p: (.95 + 0 * p, -.1 + .2 * p), through([(1.16, -.34), (1.42, -.47), (1.78, -.3), (1.9, .08), (1.8, .43), (1.48, .62), (1.17, .46)]),
               (f0, f1), rays=13, solid=.82, body=.75, sway=.5, ripple=.05, n=260, m=110)
    dors = fin(edge(top, .5, .82, -1), through([(.6, -.4), (.78, -.55), (1.0, -.53), (.95, -.28)]), (f0, f1), rays=7, solid=.8, body=.7, ripple=.04)
    anal = fin(edge(bot, .34, .98, 1), through([(.42, .36), (.62, .52), (.86, .64), (1.08, .66), (1.03, .4)]), (f0, f1), rays=12, solid=.82, body=.7, ripple=.045, n=200)
    vent = [fin(lambda p, d=d: (.27 + .04 * p, .1 + 0 * p), through([(.34 + d, .42), (.42 + d, .46)]), (f1, f1 * 1.2), rays=2, solid=.8, ripple=.03) for d in (0, .06)]
    pect = fin(lambda p: (.27 + 0 * p, .0 + .06 * p), through([(.4, -.03), (.45, .06), (.38, .13)]), (sheen, f1), rays=4, solid=.55, ripple=.03)
    return Kind(length, back, belly, skin, [vent[1], tail, dors, anal], [vent[0], pect], eye=(.105, -.03, .027), iris="e9d27a", beat=1.0, shine=.5)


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
    tail = fin(lambda p: (.97 + 0 * p, -.07 + .14 * p), through([(1.22, -.23), (1.4, -.17), (1.36, 0), (1.4, .17), (1.22, .23)]), (f0, f1), rays=8, solid=.78, sway=.8)
    feel = [thread([(.27, .19), (.36 + d, .36), (.52 + d, .47), (.76 + d, .5)], f1 * 1.1, .014, ripple=.035) for d in (0, .08)]
    pect = fin(lambda p: (.3 + 0 * p, .0 + .07 * p), through([(.44, -.04), (.49, .05), (.42, .14)]), (f1, f1 * 1.1), rays=4, solid=.5, ripple=.03)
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
    tail = fin(lambda p: (.97 + 0 * p, -.085 + .155 * p), through([(1.36, -.24), (1.2, -.1), (1.14, -.01), (1.2, .1), (1.36, .21)]), (f0, f1), rays=7, solid=.8, sway=.9)
    pelv = fin(lambda p: (.42 + .08 * p, .09 + 0 * p), through([(.5, .2), (.6, .17)]), (f0, f1), rays=3, solid=.75)
    anal = fin(lambda p: (.7 + .1 * p, .08 + 0 * p), through([(.8, .18), (.88, .14)]), (f0, f1), rays=3, solid=.75)
    pect = fin(lambda p: (.24 + .06 * p, .07 + 0 * p), through([(.4, .19), (.46, .13)]), (f1, f0), rays=3, solid=.85, ripple=.02)
    barb = [thread([(.03, .05), (-.01 - d, .1), (-.03 - d, .15)], pale * .9, .012, ripple=.02) for d in (0, .045)]
    return Kind(length, back, belly, skin, [barb[1], dors, adip, tail, pelv, anal], [pect, barb[0]], eye=(.135, -.075, .032), iris="d8c27a", beat=1.1, shine=.5)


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
    pect = fin(lambda p: (.36 + 0 * p, .0 + .09 * p), through([(.49, -.04), (.54, .06), (.48, .16)]), (f1, f0), rays=4, solid=.7, ripple=.06)
    far = [dors, anal, tail]
    if puffed:
        a = np.linspace(.12, .88, 11)
        far += [thread([(x, s * f(x) * .9), (x + (x - .5) * .2, s * (f(x) + .13))], white, .02) for s, f in ((-1, top), (1, bot)) for x in a]
    return Kind(length, back, belly, skin, far, [pect], eye=(.15, -.06, .062), iris="7fe3ff", beat=.8, shine=.6)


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


def shelf(k: float) -> dict[str, list[Kind]]:
    """Every kind, in the colours it comes in, at `k` of full size."""
    return {
        "angel": [angelfish(17 * k, "d6dde0", "1c2226", ("9fb0b6", "dfe9ec"), crown="e0a94c"),
                  angelfish(16 * k, "f4efe2", "20262a", ("e9e2d0", "ffd9a0"), crown="ff8a2b",
                            patches=[(.34, -.62, .1, "ff7a1f"), (.62, .1, .1, "1d2327"), (.48, .75, .08, "1d2327"), (.8, -.4, .06, "ff9a3d"), (.2, .3, .05, "1d2327")])],
        "betta": [betta(15 * k, "2a2f9e", "4fb6ff", ("5a3bd6", "ff4f9a")), betta(15 * k, "8e1526", "ff7a5c", ("c21f2e", "ff8f3f"))],
        "gourami": [gourami(15 * k, "f0a02e", "ffd27a", ("e8791f", "ffc24a"), throat="7a4a3a"),
                    gourami(15 * k, "5fc4e8", "e0462c", ("4fb3dd", "ff7d4a"), stripes=8)],
        "cory": [corydoras(16 * k, "a98352", "e9d6b0", "2f6b5a"), corydoras(15 * k, "e8c9a6", "fff0dc", "14181b", panda=True)],
        "puffer": [puffer(10 * k)],
        "puffed": [puffer(11 * k, True)],
    }
