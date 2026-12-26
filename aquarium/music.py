"""What is playing on this computer, as a few numbers a second, from cava. The air stones dance to it."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile

BARS = 22
CONF = f"""[general]
bars = {BARS}
framerate = 20
sleep_timer = 5
[output]
method = raw
channels = mono
raw_target = /dev/stdout
data_format = ascii
ascii_max_range = 100
"""


class Music:
    """Nothing at all when cava isn't here, or when it stops."""

    def __init__(self):
        self.p, self.levels, self.buf = None, None, b""
        if not shutil.which("cava"):
            return
        f = tempfile.NamedTemporaryFile("w", suffix=".conf", prefix="kaia-aquarium-", delete=False)
        with f:
            f.write(CONF)
        self.conf = f.name
        self.p = subprocess.Popen(["cava", "-p", self.conf], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, start_new_session=True)
        os.set_blocking(self.p.stdout.fileno(), False)

    def read(self):
        """The newest levels, 0 to 1, or None."""
        if not self.p:
            return None
        try:
            while b := os.read(self.p.stdout.fileno(), 65536):
                self.buf += b
            self.close()
            return None
        except BlockingIOError:
            pass
        lines = self.buf.split(b"\n")
        self.buf = lines[-1]
        for l in reversed(lines[:-1]):
            v = [int(x) for x in l.split(b";") if x.isdigit()]
            if len(v) == BARS:
                self.levels = [x / 100 for x in v]
                break
        return self.levels

    def close(self):
        p, self.p, self.levels = self.p, None, None
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=1)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        p.stdout.close()
        os.unlink(self.conf)
