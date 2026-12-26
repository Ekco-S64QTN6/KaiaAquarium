"""Every surprise, at three sizes: it runs, it ends, and it tidies up after itself."""
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from aquarium.eggs import EGGS, Logbook, listing
from aquarium.screen import Canvas
from aquarium.world import World

# an ordinary afternoon: some surprises keep appointments, and would start by themselves
PLAIN = time.struct_time((2026, 6, 10, 15, 20, 30, 2, 161, 1))
SIZES = {(192, 54): 1, (384, 54): 2, (80, 24): 1}
ROOM = (200, 56)                     # with the room round it


def make(w, h, panes=1, phase=.5, **kw):
    world = World(w, h, panes, seed=3, phase=phase, now=lambda: PLAIN, **kw)
    world.eggs.next_at = world.eggs.feed_at = 1e9
    return world


def play(job):
    """What went wrong with one egg at one size, or None."""
    id, (w, h) = job
    world, c, e = make(w, h, SIZES.get((w, h), 1), room=(w, h) == ROOM), Canvas(w, h), EGGS[id]
    for _ in range(30):
        world.step(.1)
    if e.when and not e.when(world):
        return None
    before = len(world.fish), len(world.schools)
    if not world.eggs.start(id):
        return f"{job}: would not start"
    n = 0
    while world.eggs.running and n < 1600:
        world.step(.1)
        n += 1
        if n % 5 == 0:
            world.draw(c)
    if world.eggs.running:
        return f"{job}: never ended"
    for _ in range(30):                       # a ripple may still be going
        world.step(.1)
        world.draw(c)
    left = {k: v for k, v in dict(overlays=len(world.overlays), shadows=len(world.shadows), hidden=world.hidden, roll=world.roll, drained=world.tank.level,
                                  away=world.room.pixel.away, dimmed=world.others != 1,
                                  seats=any(s.seats is not None for s in world.schools),
                                  gone=(len(world.fish), len(world.schools)) != before).items() if v}
    return f"{job}: left behind {left}" if left else None


class Surprises(unittest.TestCase):
    def each(self, size):
        """Every one runs, ends and tidies up."""
        with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
            self.assertEqual([r for r in pool.map(play, [(id, size) for id in EGGS], chunksize=2) if r], [])

    def test_all_on_one_monitor(self):
        self.each((192, 54))

    def test_all_on_two_monitors(self):
        self.each((384, 54))

    def test_all_with_the_room(self):
        self.each(ROOM)

    def test_all_in_a_small_terminal(self):
        self.each((80, 24))

    def test_they_turn_up_by_themselves(self):
        w = World(192, 54, seed=1, phase=.4, now=lambda: PLAIN)
        for _ in range(3000):
            w.step(.1)
        self.assertGreaterEqual(len(w.eggs.book.seen), 5)

    def test_no_fish_means_no_fish(self):
        w = World(192, 54, seed=1, phase=.4, fish=False, now=lambda: PLAIN)
        for _ in range(3000):
            w.step(.1)
        self.assertEqual((len(w.fish), len(w.schools)), (0, 0))
        self.assertFalse([k for k in w.eggs.book.seen if not EGGS[k].dry])


class Appointments(unittest.TestCase):
    def test_they_are_kept(self):
        for when, id in (((2026, 12, 14, 9, 27), "xmas"), ((2026, 6, 10, 13, 37), "leet"), ((2026, 6, 10, 11, 11), "wish")):
            w = World(192, 54, seed=1, phase=.4, now=lambda: time.struct_time((*when, 5, 0, 100, 0)))
            w.eggs.next_at = 1e9
            w.step(.1)
            self.assertIn(id, w.eggs.book.seen)


class Remembering(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "deep" / "logbook.json"

    def test_it_is_kept(self):
        b = Logbook(self.path)
        b.night()
        self.assertTrue(b.add("tux"))
        self.assertFalse(b.add("tux"))
        again = Logbook(self.path)
        self.assertEqual((again.nights, again.seen), (1, {"tux": 2}))
        self.assertIn("The penguin", listing(again))

    def test_two_tanks_at_once_lose_nothing(self):
        books = [Logbook(self.path) for _ in range(4)]
        ts = [threading.Thread(target=lambda b=b: [b.add("duck") for _ in range(25)]) for b in books]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(Logbook(self.path).seen, {"duck": 100})

    def test_an_unreadable_one_is_set_aside(self):
        self.path.parent.mkdir()
        self.path.write_text("{nope")
        self.assertEqual(Logbook(self.path).seen, {})
        self.assertEqual(self.path.with_suffix(".unreadable").read_text(), "{nope")


if __name__ == "__main__":
    unittest.main()
