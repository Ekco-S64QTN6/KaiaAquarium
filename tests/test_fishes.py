"""The fish drawn from their shapes."""
import unittest

import numpy as np

from aquarium import fishes as F


class Shapes(unittest.TestCase):
    def setUp(self):
        self.kinds = [(f"{name}[{i}]", k) for size in (.5, 1.0) for name, v in F.shelf(size).items() for i, k in enumerate(v)]
        self.kinds.append(("koi", F.koi(34, *F.KOI[0])))

    def test_every_picture_is_whole(self):
        """Nothing is cut off by the edge of its own picture, whatever the fish is doing."""
        for name, k in self.kinds:
            for phase in (0, .3, .6, .9):
                for turn in (1, -1, .4):
                    s = k.picture(phase, turn, 2, 4)
                    with self.subTest(name, phase=phase, turn=turn):
                        self.assertGreater(len(s.ch), 4)
                        self.assertTrue(s.dx.min() > 0 and s.dx.max() < s.w - 1 and s.dy.max() < s.h - 1)
                        self.assertFalse(np.isnan(s.fg).any() or np.isnan(s.fill).any())

    def test_it_faces_the_way_it_is_told(self):
        """The eye is towards the front."""
        k = F.shelf(1.0)["puffer"][0]
        for turn in (1, -1):
            s = k.picture(0, turn)
            eye = s.dx[s.ch == ord("@")]
            self.assertTrue(((eye - s.w / 2) * turn > 0).any())

    def test_the_same_moment_is_drawn_once(self):
        k = F.shelf(1.0)["cory"][0]
        self.assertIs(k.picture(.5), k.picture(1.5))


if __name__ == "__main__":
    unittest.main()
