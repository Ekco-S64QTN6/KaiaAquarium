"""The picture as a grid of characters, and the terminal it is painted on."""
from __future__ import annotations

import os
import sys

import numpy as np

SPACE = 32


class Canvas:
    """A character, a colour and a background for every cell. Colours are floats, 0 to 255."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.ch = np.full((h, w), SPACE, np.uint32)
        self.fg = np.zeros((h, w, 3), np.float32)
        self.bg = np.zeros((h, w, 3), np.float32)

    def clear(self, bg):
        self.ch.fill(SPACE)
        self.bg[:] = bg

    def text(self, x, y, s, fg, bg=None, alpha=1.0, clip=None):
        """Write a line. Spaces are written too when it has a background, and left alone otherwise."""
        x, y = int(x), int(y)
        x0, y0, x1, y1 = clip or (0, 0, self.w, self.h)
        if not y0 <= y < y1 or not 0 <= y < self.h:
            return
        for i, c in enumerate(s):
            X = x + i
            if X < x0 or X < 0:
                continue
            if X >= x1 or X >= self.w:
                break
            if bg is not None:
                self.bg[y, X] = bg if alpha >= 1 else self.bg[y, X] * (1 - alpha) + np.asarray(bg) * alpha
            if c != " " or bg is not None:
                self.ch[y, X] = ord(c)
                self.fg[y, X] = fg if alpha >= 1 else self.bg[y, X] * (1 - alpha) + np.asarray(fg) * alpha

    def cells(self, xs, ys, chs, fgs, clip=None, fills=None, alpha=1.0, solid=None):
        """Many cells at once. `fills` is a background for each, NaN where the one behind shows through;
        `solid`, when there is one, says how much of each background covers what is behind."""
        x0, y0, x1, y1 = clip or (0, 0, self.w, self.h)
        m = (xs >= max(x0, 0)) & (xs < min(x1, self.w)) & (ys >= max(y0, 0)) & (ys < min(y1, self.h))
        if not m.all():
            if not m.any():
                return
            xs, ys, chs, fgs = xs[m], ys[m], chs[m], fgs[m]
            fills = None if fills is None else fills[m]
            solid = None if solid is None else solid[m]
        if fills is not None:
            f = ~np.isnan(fills[:, 0])
            if f.any():
                X, Y, F = xs[f], ys[f], fills[f]
                k = alpha if solid is None else solid[f][:, None] * alpha
                self.bg[Y, X] = F if solid is None and alpha >= 1 else self.bg[Y, X] * (1 - k) + F * k
        self.ch[ys, xs] = chs
        self.fg[ys, xs] = fgs if alpha >= 1 else self.bg[ys, xs] * (1 - alpha) + fgs * alpha

    def stamp(self, sp, x, y, tint=(1.0, 1.0, 1.0), clip=None, alpha=1.0, glow=1.0):
        """Draw a sprite with its top left corner at x, y, lit by `tint`. What glows ignores the dark."""
        if alpha <= 0:
            return
        t = np.asarray(tint, np.float32)
        lit = np.where(sp.glow[:, None], np.maximum(t, glow), t)
        self.cells(sp.dx + int(round(x)), sp.dy + int(round(y)), sp.ch, sp.fg * lit, clip,
                   sp.fill * lit if sp.filled else None, alpha, sp.solid)


def _pack(a: np.ndarray, mask: int) -> np.ndarray:
    q = np.clip(a, 0, 255).astype(np.uint32) & mask
    return (q[..., 0] << 16) | (q[..., 1] << 8) | q[..., 2]


class Painter:
    """Turns canvases into escape codes, sending only the cells that changed."""

    def __init__(self):
        self.prev = None
        self._fg: dict[int, str] = {}
        self._bg: dict[int, str] = {}
        self.sent = 0

    def reset(self):
        self.prev = None

    def frame(self, c: Canvas) -> bytes:
        fg, bg, ch = _pack(c.fg, 0xF8), _pack(c.bg, 0xFE), c.ch
        fg = np.where(ch == SPACE, 0, fg)
        if self.prev is None or self.prev[0].shape != ch.shape:
            ys, xs = np.divmod(np.arange(ch.size), c.w)
        else:
            p = self.prev
            ys, xs = np.nonzero((ch != p[0]) | (fg != p[1]) | (bg != p[2]))
        self.prev = (ch.copy(), fg, bg)
        self.sent = len(xs)
        if not self.sent:
            return b""
        out = []
        add = out.append
        F, B = self._fg, self._bg
        cy = cx = cf = cb = -1
        for y, x, k, f, b in zip(ys.tolist(), xs.tolist(), ch[ys, xs].tolist(), fg[ys, xs].tolist(), bg[ys, xs].tolist()):
            if y != cy or x != cx:
                add(f"\x1b[{y + 1};{x + 1}H")
            if b != cb:
                s = B.get(b)
                if s is None:
                    s = B[b] = f"\x1b[48;2;{b >> 16};{b >> 8 & 255};{b & 255}m"
                add(s)
                cb = b
            if f != cf and k != 32:
                s = F.get(f)
                if s is None:
                    s = F[f] = f"\x1b[38;2;{f >> 16};{f >> 8 & 255};{f & 255}m"
                add(s)
                cf = f
            add(chr(k))
            cy, cx = y, x + 1
        if len(F) > 60000:
            F.clear()
        if len(B) > 60000:
            B.clear()
        # one synchronised update, so half a frame is never shown
        return ("\x1b[?2026h" + "".join(out) + "\x1b[?2026l").encode()


class Terminal:
    """Raw keys, the alternate screen, the mouse; all of it put back on the way out."""

    def __init__(self, mouse=True):
        import termios
        self.t = termios
        self.fd = sys.stdin.fileno()
        self.out = sys.stdout.fileno()
        self.mouse = mouse
        self.old = None

    def __enter__(self):
        import tty
        self.old = self.t.tcgetattr(self.fd)
        tty.setraw(self.fd, self.t.TCSANOW)
        self.write(b"\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J" + (b"\x1b[?1000h\x1b[?1006h" if self.mouse else b"")
                   + b"\x1b]2;KAIA // AQUARIUM\x07")
        return self

    def __exit__(self, *_):
        try:
            self.write(b"\x1b[?1006l\x1b[?1000l\x1b[?7h\x1b[?25h\x1b[0m\x1b[?1049l")
        finally:
            self.t.tcsetattr(self.fd, self.t.TCSANOW, self.old)

    def write(self, b: bytes):
        v = memoryview(b)
        while v:
            v = v[os.write(self.out, v):]

    def size(self):
        s = os.get_terminal_size(self.out)
        return max(20, s.columns), max(10, s.lines)

    def keys(self, wait: float) -> bytes:
        import select
        if select.select([self.fd], [], [], max(0, wait))[0]:
            return os.read(self.fd, 4096)
        return b""
