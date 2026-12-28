"""The escape codes the painter sends draw exactly the picture, and only what changed is sent."""
import re
import unittest

import numpy as np

from aquarium.screen import SPACE, Canvas, Painter
from aquarium.sprites import NEON
from aquarium.world import World

CODE = re.compile(r"\x1b\[(\d+);(\d+)H|\x1b\[(3|4)8;2;(\d+);(\d+);(\d+)m|\x1b\[\?2026[hl]|(.)", re.S)


class Screen:
    """Just enough of a terminal."""

    def __init__(self, w, h):
        self.ch = np.full((h, w), SPACE, np.uint32)
        self.fg, self.bg = np.zeros((h, w, 3), int), np.zeros((h, w, 3), int)
        self.x = self.y = 0
        self.f = self.b = (0, 0, 0)

    def feed(self, data: bytes):
        for m in CODE.finditer(data.decode()):
            if m[1]:
                self.y, self.x = int(m[1]) - 1, int(m[2]) - 1
            elif m[3]:
                c = tuple(int(m[i]) for i in (4, 5, 6))
                self.f, self.b = (c, self.b) if m[3] == "3" else (self.f, c)
            elif m[7]:
                self.ch[self.y, self.x], self.bg[self.y, self.x] = ord(m[7]), self.b
                self.fg[self.y, self.x] = self.f
                self.x += 1


class Painting(unittest.TestCase):
    def test_the_terminal_ends_up_with_the_picture(self):
        w = World(120, 40, seed=2, phase=.5)
        c, p, s = Canvas(120, 40), Painter(), Screen(120, 40)
        for _ in range(60):
            w.step(.1)
            w.draw(c)
            s.feed(p.frame(c))
            drawn = c.ch != SPACE
            self.assertTrue((s.ch == c.ch).all())
            self.assertTrue((s.bg == (np.clip(c.bg, 0, 255).astype(int) & 0xFE)).all())
            self.assertTrue((s.fg[drawn] == (np.clip(c.fg, 0, 255).astype(int) & 0xF8)[drawn]).all())

    def test_nothing_is_sent_when_nothing_changed(self):
        c, p = Canvas(20, 5), Painter()
        c.text(2, 2, "hello", (255, 255, 255))
        p.frame(c)
        self.assertEqual(p.sent, 100)
        self.assertEqual(p.frame(c), b"")
        self.assertEqual(p.sent, 0)
        c.text(2, 2, "jello", (255, 255, 255))
        p.frame(c)
        self.assertEqual(p.sent, 1)

    def test_transparent_sprites_leave_the_fish_behind_them_intact(self):
        c = Canvas(20, 5)
        c.text(0, 2, "******", (255, 255, 255))
        c.stamp(NEON[0], 0, 2, alpha=0)
        self.assertTrue((c.ch[2, :6] == ord("*")).all())

    def test_drawing_off_the_edge_is_cut_not_an_error(self):
        c = Canvas(10, 3)
        c.text(-3, 1, "abcdefghijklmnopq", (9, 9, 9))
        c.text(2, 7, "below", (9, 9, 9))
        self.assertEqual("".join(map(chr, c.ch[1])), "defghijklm")


if __name__ == "__main__":
    unittest.main()
