"""Every drawing: its colours fit it, and it can turn round."""
import unittest

import numpy as np

from aquarium import sprites as S


def every():
    for name, v in vars(S).items():
        if not name.startswith("_"):
            for i, s in enumerate(v if isinstance(v, list) else [v]):
                if isinstance(s, S.Sprite):
                    yield f"{name}[{i}]", s


class Drawings(unittest.TestCase):
    def test_there_are_drawings(self):
        self.assertGreater(len(list(every())), 50)

    def test_cells_are_inside_and_have_colours(self):
        for name, s in every():
            with self.subTest(name):
                self.assertTrue(((s.dx >= 0) & (s.dx < s.w) & (s.dy >= 0) & (s.dy < s.h)).all())
                self.assertEqual(s.fg.shape, (len(s.ch), 3))
                self.assertFalse(np.isnan(s.fg).any())

    def test_turning_round_twice_is_the_same_fish(self):
        for name, s in every():
            with self.subTest(name):
                f = object.__new__(S.Sprite)
                for a in ("w", "h", "dx", "dy", "ch", "fg", "fill", "glow", "filled", "solid"):
                    setattr(f, a, getattr(s.flip(), a))
                f._flip = None
                back = f.flip()
                self.assertTrue((back.dx == s.dx).all() and (back.ch == s.ch).all())


if __name__ == "__main__":
    unittest.main()
