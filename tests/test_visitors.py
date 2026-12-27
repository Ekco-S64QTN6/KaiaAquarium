"""A visitor comes from outside the glass, crosses once and leaves room for the next."""
import itertools
import unittest

import numpy as np

from aquarium.fishes import BETTAS
from aquarium.screen import Canvas
from aquarium.species import SPECIES
from aquarium.world import World


class FieldGuide(unittest.TestCase):
    def test_distinct_profiles_and_clear_eyes(self):
        for size in (.5, 1.15):
            profiles = set()
            for key, spec in SPECIES.items():
                kind = spec.build(size)
                with self.subTest(key, size=size):
                    for t, turn in ((0, 1), (.23, 0), (.78, -.5), (.92, -1)):
                        sprite = kind.picture(t, turn, 2, 4, .375)
                        eyes = np.isin(sprite.ch, list(map(ord, "oO@")))
                        self.assertEqual(eyes.sum(), 1 if turn else 2)
                        self.assertTrue(np.isfinite(sprite.fg).all())
                        self.assertTrue(np.isfinite(sprite.fill).all())
                        self.assertTrue((sprite.dx > 0).all() and (sprite.dx < sprite.w - 1).all())
                    f = kind.picture(0)
                    profiles.add(tuple(zip(f.dx, f.dy)))
            self.assertEqual(len(profiles), len(SPECIES))

    def test_seeded_rotation_leaves_out_the_resident(self):
        def order():
            w = World(192, 54, seed=17)
            visitors = w.visitors
            resident = visitors.resident
            self.assertIn(resident, BETTAS)
            cycle = [visitors.pick() for _ in range(len(SPECIES) - 1)]
            self.assertEqual(set(cycle), set(SPECIES) - {resident})
            self.assertFalse(any(a in BETTAS and b in BETTAS for a, b in itertools.pairwise(cycle)))
            return cycle

        self.assertEqual(order(), order())

    def test_tour_shows_each_once_including_a_named_first_guest(self):
        w = World(80, 24, seed=10, tour=True)
        v = w.visitors
        v.invite("crown")
        order = []
        for _ in range(3500):
            old = v.current
            w.t += .1
            v.step(.1)
            if v.current and v.current != old:
                order.append(v.current.key)
                if len(order) == len(SPECIES):
                    break
        self.assertEqual(order[0], "crown")
        self.assertCountEqual(order, SPECIES.keys())

    def test_complete_crossings_in_both_directions(self):
        directions = set()
        for width, height, panes in ((80, 24, 1), (384, 54, 2)):
            w = World(width, height, panes, seed=5, phase=.5)
            c = Canvas(width, height)
            v = w.visitors
            count = w.count()
            for key in ("discus", "knife", "double", "danio"):
                v.invite(key)
                v.step(.05)
                f = v.current
                directions.add(f.face)
                self.assertEqual(w.count(), count + 1)
                c.clear(0)
                f.draw(c)
                self.assertFalse((c.ch != 32).any())
                crossed = False
                for _ in range(520):
                    w.t += .1
                    v.step(.1)
                    if not v.current:
                        break
                    if not crossed and abs(f.x - width / 2) < 2:
                        c.clear(0)
                        f.draw(c)
                        crossed = (c.ch != 32).any()
                self.assertTrue(crossed)
                self.assertIsNone(v.current)
                self.assertEqual(w.count(), count)
                self.assertGreater((f.x - width / 2) * f.face, width / 2)
                c.clear(0)
                f.draw(c)
                self.assertFalse((c.ch != 32).any())
        self.assertEqual(directions, {-1, 1})

    def test_empty_small_and_busy_tanks(self):
        for world in (World(192, 54, fish=False), World(40, 12)):
            self.assertIsNone(world.visitors.invite("barb"))
            world.t = 40
            world.step(.1)
            self.assertIsNone(world.visitors.current)
        w = World(120, 38, seed=4)
        w.eggs.start("duel")
        w.visitors.invite("glass")
        w.step(.1)
        self.assertIsNone(w.visitors.current)
        for _ in range(105):
            w.step(.1)
        first = w.visitors.current
        self.assertEqual(first.key, "glass")
        w.visitors.invite("molly")
        w.visitors.invite("knife")
        self.assertIs(first, w.visitors.current)
        for _ in range(48):
            w.step(.1)
        self.assertEqual(w.visitors.current.key, "knife")
        self.assertIsNone(w.visitors.pending)
