"""The fish drawn from their shapes."""
import unittest
from unittest.mock import patch

import numpy as np

from aquarium import fishes as F
from aquarium.screen import Canvas
from aquarium.world import World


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

    def test_turns_keep_the_face_at_half_steps(self):
        eyes = list(map(ord, "oO@"))
        for name, k in self.kinds:
            if k.above:
                continue
            for turn in (-1, -.5, -.125, 0, .25, .375, 1):
                for ox, oy in ((0, 0), (2, 0), (0, 4), (2, 4)):
                    with self.subTest(name, length=k.length, turn=turn, ox=ox, oy=oy):
                        f = k.picture(.2, turn, ox, oy, pitch=.375)
                        cols = f.dx[np.isin(f.ch, eyes)]
                        if abs(turn) <= .25:
                            self.assertEqual(len(cols), 2)
                            self.assertGreaterEqual(np.ptp(cols), 1)
                        else:
                            self.assertEqual(len(cols), 1)
                            self.assertGreater((cols[0] - (k.w - 1) / 2 - ox / F.SX) * turn, 0)

    def test_tail_flexes_while_the_eye_stays_put(self):
        for name, kinds in F.shelf(1.15).items():
            k = kinds[0]
            poses = [k.picture(i / F.PHASES) for i in range(F.PHASES)]
            with self.subTest(name):
                eyes = [np.isin(f.ch, list(map(ord, "oO@"))) for f in poses]
                self.assertEqual(len({(f.dx[m].item(), f.dy[m].item()) for f, m in zip(poses, eyes)}), 1)
                self.assertGreater(np.ptp([f.dx.min() for f in poses]), 0)
                self.assertIs(k.picture(0, -1, -2), k.picture(0, 1, 2).flip())

    def test_pale_fins_do_not_form_a_bright_outline(self):
        for k in (F.shelf(1.15)["angel"][0], F.betta(17, "double")):
            for i in range(F.PHASES):
                with self.subTest(fish=k.pattern, phase=i):
                    f = k.picture(i / F.PHASES)
                    ink = np.zeros((f.h, f.w), bool)
                    y, x = f.dy, f.dx
                    ink[y, x] = True
                    inside = ink[y, x - 1] & ink[y, x + 1] & ink[y - 1, x] & ink[y + 1, x]
                    self.assertLess(f.fg[~inside].mean(), f.fg[inside].mean())

    def test_a_climb_lifts_the_nose(self):
        k = F.shelf(1.15)["angel"][0]
        for way in (1, -1):
            up = k.picture(.5, way, pitch=.75)
            down = k.picture(.5, way, pitch=-.75)
            self.assertLess(up.dy[up.ch == ord("O")].item(), down.dy[down.ch == ord("O")].item())

    def test_tail_follows_the_turn_while_the_face_stays_forward(self):
        k = F.betta(17, "double")
        left, right = [k.picture(.35, 0, lag=side) for side in (-.45, .45)]
        self.assertLess(left.dx.min(), right.dx.min())
        self.assertLess(left.dx.max(), right.dx.max())
        eyes = [sorted(f.dx[f.ch == ord("O")]) for f in (left, right)]
        self.assertEqual(len(eyes[0]), 2)
        self.assertEqual(eyes[0], eyes[1])

    def test_quarter_steps_keep_both_eyes_and_cache_distinct_poses(self):
        for scale in (.5, 1.15):
            k = F.betta(15 * scale, "crown")
            poses = [k.picture(.35, -.25, dx, dy, .5, -.3) for dx in (-1, 0, 1, 2) for dy in (-2, 0, 2, 4)]
            self.assertEqual(len(set(poses)), 16)
            for pose in poses:
                self.assertEqual(np.isin(pose.ch, list(map(ord, "oO@"))).sum(), 2)


class Swimming(unittest.TestCase):
    def test_a_betta_pauses_and_then_leaves_the_glass(self):
        w = World(192, 54, seed=2, phase=.5)
        f = next(f for f in w.fish if f.name == "betta")
        w.fish = [f]
        f.until, f.goal = 20, (f.x, f.y)
        with patch.object(w.rng, "random", return_value=.2):
            for _ in range(24):
                w.t += .05
                f.step(.05)
        self.assertEqual(f.turn, 0)
        self.assertLess(abs(f.vx), .2)
        for _ in range(52):
            w.t += .05
            f.step(.05)
        self.assertFalse(f.pause_until)
        self.assertGreater(abs(f.turn), .1)

    def test_a_fast_loach_stays_in_one_piece(self):
        w = World(192, 54, seed=2, phase=.5)
        loach = w.loaches[0]
        with patch.object(w.rng, "random", return_value=.02):
            loach._think()
        self.assertEqual(loach.mode, "dance")
        w.pace = 2
        for _ in range(50):
            loach.step(.12)
            dx, dy = np.diff(loach.trail, axis=0).T
            np.testing.assert_allclose(np.hypot(dx, 2 * dy), .5)

    def test_neons_leave_room_for_the_letters(self):
        w = World(192, 54, seed=2, phase=.5)
        c, school = Canvas(192, 54), w.neons
        school.p[:] = (30, 12)
        school.draw(c)
        self.assertTrue((c.ch[11] != 32).any())
        school.seats = school.p.copy()
        c.clear(0)
        school.draw(c)
        self.assertEqual(np.flatnonzero((c.ch != 32).any(axis=1)).tolist(), [12])


if __name__ == "__main__":
    unittest.main()
