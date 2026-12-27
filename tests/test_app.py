"""The real program in a made-up terminal: keys, clicks, a resize, and how it leaves."""
import fcntl
import os
import pty
import select
import signal
import struct
import sys
import tempfile
import termios
import time
import unittest
from pathlib import Path

from aquarium.app import Keys

SCRIPT = str(Path(__file__).resolve().parent.parent / "kaia-aquarium.py")


def run(args, script, cols=120, rows=40, limit=20):
    """`script` is (seconds, bytes | signal | (cols, rows)). Gives the exit code, the time and the output."""
    with tempfile.TemporaryDirectory() as state:
        pid, fd = pty.fork()
        if pid == 0:
            os.environ["XDG_STATE_HOME"] = state
            os.execv(sys.executable, [sys.executable, SCRIPT, "--no-music", *args])
        size = lambda c, r: fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", r, c, 0, 0))
        size(cols, rows)
        out, steps, t0 = b"", list(script), None
        began = time.monotonic()
        while time.monotonic() - began < limit:
            if select.select([fd], [], [], .02)[0]:
                try:
                    out += os.read(fd, 1 << 20)
                except OSError:
                    break
                if t0 is None and b"\x1b[?2026l" in out:       # the clock starts with the first picture
                    t0 = time.monotonic()
            while t0 and steps and time.monotonic() - t0 > steps[0][0]:
                a = steps.pop(0)[1]
                if isinstance(a, bytes):
                    os.write(fd, a)
                elif isinstance(a, tuple):
                    size(*a)
                else:
                    os.kill(pid, a)
        else:
            os.kill(pid, signal.SIGKILL)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        os.close(fd)
        return code, time.monotonic() - (t0 or began), out


class Running(unittest.TestCase):
    def leaves(self, got, before=5):
        code, secs, out = got
        self.assertEqual(code, 0, out[-1500:].decode(errors="replace"))
        self.assertLess(secs, before)
        self.assertIn(b"\x1b[?1049l", out[-300:])
        self.assertIn(b"\x1b[?25h", out[-300:])

    def test_everything_a_person_can_press(self):
        keys = b" fltpbeg" + b"g?" + b"?n0"
        script = [(.2 + i * .1, bytes([k])) for i, k in enumerate(keys)]
        script += [(1.8, b":tux\r"), (2.0, b":sudo rm\r"), (2.2, b":nonsense\r"), (2.4, b"\x1b[<0;60;20M\x1b[<0;60;20m"), (2.6, b"\x1b[<0;60;3M"),
                   (2.8, (60, 20)), (3.2, (200, 50)), (3.6, b"0"), (3.8, b"\x1b[A\x1b[A\x1b[B\x1b[B\x1b[D\x1b[C\x1b[D\x1b[Cba"), (4.4, b"q")]
        self.leaves(run([], script), 8)

    def test_a_saver_ends_at_any_key(self):
        self.leaves(run(["--saver"], [(1, b"x")]), 3)

    def test_inviting_a_visitor_and_reading_the_guide(self):
        script = [(.15, b"V"), (.32, b"\x1b[C"), (.48, b"V"), (.6, b"i"),
                  (.75, b":visit knife\r"), (.94, b"v"), (1.1, b"q")]
        self.leaves(run(["--tour", "--betta", "veil", "--visit", "crown"], script, 80, 24), 3)

    def test_a_saver_ends_at_a_click(self):
        self.leaves(run(["--saver"], [(1, b"\x1b[<0;5;5M")]), 3)

    def test_being_stopped_puts_the_terminal_back(self):
        self.leaves(run(["--saver", "--empty"], [(1, signal.SIGTERM)]), 3)

    def test_a_tiny_terminal(self):
        self.leaves(run([], [(1, (20, 6)), (1.5, (3, 2)), (2, b"q")]), 4)


class Reading(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(list(Keys().parse(b"a\x1b[A\x1bOB\x1b[<0;12;7M\x1b[<0;12;7m\x1b[<64;1;1M\x1b")),
                         ["a", "up", "down", (11, 6), "wheel", "esc"])


if __name__ == "__main__":
    unittest.main()
