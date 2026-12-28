"""kaia-aquarium: the tank in this terminal, or over the whole desktop as a screensaver."""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import palette as P
from .eggs import EGGS, Logbook, default_book, listing
from .fishes import BETTAS
from .screen import Canvas, Painter, Terminal
from .species import SPECIES
from .world import World

HERE = Path(__file__).resolve().parent
HELP = ["KAIA // AQUARIUM", "",
        "space  feed them          t  tap the glass", "l      on to the next     b  bubbles",
        "       light              g  the logbook", "e      a surprise         q  leave",
        "v      next visitor       i  identify visitor",
        "V      field guide       <>  page through lists",
        "0      no fish, as at     :  type something", "       home                  click things",
        "", ":visit crown    invite a copper crowntail"]
KONAMI = ["up", "up", "down", "down", "left", "right", "left", "right", "b", "a"]
ALIAS = {"kaia": "signature", "pixel": "rounds", "disco": "afterhours", "party": "afterhours", "flip": "octahedron", "feed": "feeding",
         "penguin": "tux", "linux": "tux", "sub": "astra", "shark": "fin", "moo": "cow", "fortune": "wanda", "love": "heart",
         "cat": "eyes", "neo": "matrix", "dvd": "corner", "space": "invader", "fish": "bigfish", "radio": "numbers",
         "core": "segfault", "tcp": "handshake", "snail": "race", "dragon": "knight", "ufo": "abduction", "water": "algae"}
REPLIES = {"sudo": "you're not in the sudoers file. pixel has been told.", "rm": "no.", "vim": "you're already in it. you can't leave.",
           "emacs": "the tank's only twenty gallons.", "ls": "plants  loaches  opinions", "make": "nothing to be done for `fish`.",
           "man": "no manual entry for fish. that's the whole problem.", "whoami": "somebody up too late.", "ekco": "hi, ekco.",
           "starkind": "thirty percent. i know. i remember.", "xyzzy": "nothing happens. a loach looks up.", "42": "that's the ph. no it isn't.",
           "coffee": "already on it.", "ping": "64 bytes from tank: ttl=20", "exit": "", "hello": "hey."}
PARTS = {"night": 0.0, "sunrise": .27, "day": .5, "sunset": .76}


def loadavg():
    at, v = -9.0, 0.0

    def read():
        nonlocal at, v
        if time.monotonic() - at > 5:
            at, v = time.monotonic(), os.getloadavg()[0]
        return v
    return read


class Keys:
    """Raw input as words: single characters, 'up', 'esc', and clicks as (x, y)."""
    PAT = re.compile(rb"\x1b\[<(\d+);(\d+);(\d+)([Mm])|\x1b\[([ABCD])|\x1bO([ABCD])|\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b|[^\x1b]")
    ARROW = {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}

    def parse(self, raw: bytes):
        for m in self.PAT.finditer(raw):
            if m[4]:
                if m[4] == b"M" and int(m[1]) < 3:
                    yield (int(m[2]) - 1, int(m[3]) - 1)
                elif m[4] == b"M":
                    yield "wheel"
            elif m[5] or m[6]:
                yield self.ARROW[m[5] or m[6]]
            elif m[0] == b"\x1b":
                yield "esc"
            elif len(m[0]) == 1:
                yield chr(m[0][0])


class App:
    def __init__(self, a):
        self.a, self.seed = a, a.seed if a.seed is not None else random.randrange(1 << 30)
        self.book = Logbook(None if a.no_log else default_book())
        self.phase, self.fish = a.phase, not a.empty
        self.history: list[str] = []
        self.typing: str | None = None
        self.panel: str | None = None
        self.page = 0
        self.quiet = False

    def panes(self, w, h):
        if self.a.panes:
            return self.a.panes
        return max(1, round(w / (2 * h) / 1.78)) if self.a.saver and w / (2 * h) > 2.6 else 1

    def build(self, w, h):
        a = self.a
        self.w = World(w, h, self.panes(w, h), self.seed, self.phase, 86400 if a.clock else a.day * 60,
                       self.fish, self.book, load=loadavg(), room=a.room, tour=a.tour, betta=a.betta)
        if a.visit:
            self.w.visitors.invite(a.visit)
        self.c, self.painter = Canvas(w, h), Painter()
        for e in a.egg or ():
            if not self.w.eggs.start(e):
                self.tell(f"{e} can't happen in this tank right now.")

    def run(self) -> int:
        a = self.a
        self.book.night()

        def stop(*_):
            raise KeyboardInterrupt
        for s in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, stop)
        music = None
        try:
            with Terminal() as term:
                if not a.no_music:
                    from .music import Music
                    music = Music()
                size = term.size()
                self.build(*size)
                keys, frame, t0 = Keys(), 1 / a.fps, time.monotonic()
                last = due = t0
                while True:
                    now = time.monotonic()
                    raw = term.keys(due - now)
                    if raw:
                        for k in keys.parse(raw):
                            if a.saver:
                                if time.monotonic() - t0 > .5:
                                    return 0
                            elif not self.key(k):
                                return 0
                    now = time.monotonic()
                    if now < due:
                        continue
                    due += frame
                    if due <= now:  # Resuming after a stall shouldn't cause a burst of frames.
                        due = now + frame
                    current = term.size()
                    if current != size:
                        size = current
                        self.phase = self.w.light.phase
                        term.write(b"\x1b[2J")
                        self.build(*size)
                    self.w.levels = music.read() if music else None
                    self.w.step(now - last)
                    last = now
                    self.w.draw(self.c)
                    self.over(self.c)
                    term.write(self.painter.frame(self.c))
        except KeyboardInterrupt:
            return 0
        except OSError as e:                             # the window closed under it
            if e.errno in (5, 32):
                return 0
            raise
        finally:
            if music:
                music.close()

    # -- a person at the keys

    def key(self, k) -> bool:
        w = self.w
        if isinstance(k, tuple):
            self.click(*k)
            return True
        if k in ("\x03", "\x04"):
            return False
        if self.typing is not None:
            if k in ("\r", "\n"):
                s, self.typing = self.typing.strip().lower(), None
                return self.command(s)
            if k == "esc":
                self.typing = None
            elif k in ("\x7f", "\x08"):
                self.typing = self.typing[:-1]
            elif len(k) == 1 and k.isprintable() and len(self.typing) < 40:
                self.typing += k
            return True
        self.history = (self.history + [k])[-10:]
        if self.history == KONAMI:
            self.history = []
            self.tell("up up down down. of course.")
            w.eggs.start("afterhours") if w.big and not w.eggs.on_stage() else w.eggs.surprise()
            return True
        if self.panel and k in ("left", "right", "<", ">"):
            self.page += 1 if k in ("right", ">") else -1
            return True
        if self.panel and k in ("esc", "q", "?", "h", "g", "V"):
            self.panel = None
            self.page = 0
            return True
        if k in ("q", "esc"):
            return False
        if k in (" ", "f"):
            w.feed()
        elif k == "l":
            w.light.jump()
        elif k == "t":
            w.tap(w.rng.uniform(w.lay.x0 + 10, w.lay.x1 - 10), w.rng.uniform(w.lay.surface + 4, w.lay.bottom - 8))
        elif k == "p" and w.lay.room:
            self.tell("pixel is busy.") if not EGGS["rounds"].when(w) else w.eggs.start("rounds")
        elif k == "b":
            w.burst(w.rng.uniform(w.lay.x0 + 10, w.lay.x1 - 10), w.lay.bottom - w.lay.sand - 1, 40, 5)
        elif k == "e":
            w.eggs.surprise()
        elif k == "v":
            self.invite()
        elif k == "V":
            self.panel = "visitors"
        elif k == "i":
            guest = w.visitors.current
            if guest:
                self.tell(f"{guest.spec.name.lower()}. just passing through.")
            elif w.big and w.stocked:
                self.tell(f"the regular is a {SPECIES[w.visitors.resident].name.lower()}.")
            else:
                self.tell("no visitors right now.")
        elif k == "0":
            self.fish, self.phase = not self.fish, w.light.phase
            self.build(w.lay.w, w.lay.h)
            self.tell("as it actually is." if not self.fish else "and back to wishful thinking.")
        elif k == "g":
            self.panel = "log"
        elif k in ("?", "h"):
            self.panel = "help"
        elif k == "n" and w.lay.room:
            self.quiet = not self.quiet
        elif k == ":":
            self.typing = ""
        return True

    def tell(self, words):
        """An answer to whoever is typing."""
        w = self.w
        if w.lay.room:
            w.say(words)
        else:
            w.pop((w.lay.w - len(words)) // 2 - 2, w.lay.bottom - 5, [words], 4, P.GREEN)

    def invite(self, key=None):
        if key and key not in SPECIES:
            self.tell("try :visit crown or :visit discus.")
            return
        name = self.w.visitors.invite(key)
        self.tell(f"coming up. {name.lower()}." if name else "visitors need a stocked tank at least 48 by 14.")

    def command(self, s: str) -> bool:
        w = self.w
        if s in ("q", "q!", "wq", "x", "quit", "exit"):
            return False
        if not s:
            return True
        word = s.split()[0]
        id = ALIAS.get(word, word)
        if word in PARTS:
            w.light.phase = PARTS[word]
        elif word == "help":
            self.panel = "help"
        elif word == "visitors":
            self.panel = "visitors"
        elif word == "visit":
            self.invite(s[5:].strip() or None)
        elif word in REPLIES:
            self.tell(REPLIES[word])
        elif id in EGGS:
            if not w.eggs.start(id):
                self.tell("not right now.")
        else:
            self.tell(f"{word}: command not found. fish: also not found.")
        return True

    def click(self, x, y):
        w = self.w
        lay, T = w.lay, w.tank
        inside = lambda at, wide, high: at and at[0] <= x < at[0] + wide and at[1] <= y < at[1] + high
        if self.panel:
            self.panel = None
        elif lay.room and x >= lay.x1 + 2 and y > lay.bottom - 14:
            w.room.pixel.mode, w.room.pixel.until = "sit", w.t + 30
            w.room.pixel.mrrp(w.rng.choice(("MRRP", "prrrr", "*slow blink*")))
        elif lay.room and x < lay.x0 - 2:
            w.eggs.start("sign")
        elif lay.x0 <= x < lay.x1 and y <= lay.surface + 1:
            w.feed(x)
        elif inside(T.machine, 38, 10):
            w.machine.next()
        elif inside(T.chest, 16, 4):
            w.eggs.start("chest")
        elif s := next((s for s in w.snails if abs(s.x - x) < 4 and abs(s.y - y) < 2), None):
            s.shy = 6
        elif lay.x0 <= x < lay.x1 and y < lay.bottom:
            w.tap(x, y)

    def over(self, c):
        """Help, the logbook and the prompt, over the picture."""
        y = c.h - 1
        if self.quiet and self.typing is None and self.w.lay.room:
            c.ch[y], c.bg[y] = 32, c.bg[max(0, y - 1)]
        if self.typing is not None:
            c.text(0, y, (":" + self.typing + ("█" if self.w.t % 1 < .55 else " ")).ljust(c.w), P.GREEN, P.scale(P.PANEL, .9))
        if self.panel:
            if self.panel == "visitors":
                rows = ["KAIA // FIELD GUIDE    :visit NAME", ""]
                rows += [f"{key:<11} {spec.name}" for key, spec in SPECIES.items()]
            else:
                rows = HELP if self.panel == "help" else listing(self.book).splitlines()
            high = max(1, c.h - 4)
            width = max(map(len, rows)) + 2
            cols = max(1, (c.w - 4) // width)
            if len(rows) > cols * high:
                high = max(1, high - 1)
                pages = -(-len(rows) // (cols * high))
                self.page %= pages
                start = self.page * cols * high
                rows = rows[start:start + cols * high]
            else:
                pages = 1
            rows = [r.ljust(width) for r in rows]
            lines = ["".join(rows[i::high]) for i in range(min(high, len(rows)))]
            if pages > 1:
                lines.append(f"<  {self.page + 1}/{pages}  >")
            wide = min(c.w - 4, max(len(l.rstrip()) for l in lines))
            x, y = (c.w - wide - 4) // 2, max(0, (c.h - len(lines) - 2) // 2)
            bg = P.scale(P.PANEL, .8)
            c.text(x, y, "." + "-" * (wide + 2) + ".", P.GREEN, bg)
            for i, l in enumerate(lines):
                c.text(x, y + 1 + i, "| " + l[:wide].ljust(wide) + " |", P.TEXT if "[x]" in l or self.panel != "log" else P.DIM, bg)
            c.text(x, y + 1 + len(lines), "`" + "-" * (wide + 2) + "'", P.GREEN, bg)


def play(args: list[str]) -> int:
    """Over every monitor, in a kitty window of its own; KWin's rule kaia-aquarium spreads it out."""
    cmd = ["kitty", "--class", "kaia-aquarium", "--title", "KAIA // AQUARIUM", "--config", str(HERE / "kitty.conf"),
           sys.executable, str(HERE.parent / "kaia-aquarium.py"), "--saver", *args]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)

    def stop(*_):
        p.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    return p.wait()


def film(a) -> int:
    """A still or a clip, drawn without a terminal."""
    from .shot import Shooter
    w, h = map(int, a.size.lower().split("x"))
    app = App(a)
    app.build(w, h)
    sh, dt = Shooter(), 1 / a.fps
    for _ in range(int(a.at * a.fps)):
        app.w.step(dt)
    app.w.draw(app.c)
    if a.still:
        sh.save(app.c, a.still)
        return 0
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w * sh.cw}x{h * sh.ch}", "-r", str(a.fps),
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.clip],
                         stdin=subprocess.PIPE)
    try:
        for _ in range(int(a.seconds * a.fps)):
            app.w.step(dt)
            app.w.draw(app.c)
            p.stdin.write(sh.array(app.c).tobytes())
    finally:
        p.stdin.close()
        code = p.wait()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kaia-aquarium", description="Kaia's planted tank, in a terminal. Press ? inside for the keys.")
    ap.add_argument("--play", action="store_true", help="over the whole desktop, as the screensaver: any key ends it")
    ap.add_argument("--saver", action="store_true", help="in this terminal, but any key ends it")
    ap.add_argument("--empty", action="store_true", help="no fish, as it is at home")
    ap.add_argument("--visitors", action="store_true", help="list visiting fish and betta styles")
    ap.add_argument("--visit", choices=SPECIES, metavar="NAME", help="invite this fish first (see --visitors)")
    ap.add_argument("--betta", choices=BETTAS, metavar="STYLE", help="choose the resident betta in a large tank")
    ap.add_argument("--tour", action="store_true", help="show each visitor in turn, with names and shorter crossings")
    ap.add_argument("--room", action="store_true", help="with the room around it: her window, Pixel, and what she says")
    ap.add_argument("--day", type=float, default=20, metavar="MIN", help="minutes a day in the tank takes (20)")
    ap.add_argument("--clock", action="store_true", help="the tank keeps real time instead")
    ap.add_argument("--phase", type=float, help="the hour it starts at, 0 to 1 (now)")
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--panes", type=int, help="how many monitors it is spread over (worked out)")
    ap.add_argument("--seed", type=int, help="the same tank again")
    ap.add_argument("--no-music", action="store_true", help="bubbles that don't dance to what is playing")
    ap.add_argument("--no-log", action="store_true", help="leave the logbook alone")
    ap.add_argument("--log", action="store_true", help="print the logbook: what has been seen, and hints for the rest")
    ap.add_argument("--egg", action="append", metavar="NAME", help="start with something happening (see --spoilers)")
    ap.add_argument("--spoilers", action="store_true", help="list everything that can turn up")
    ap.add_argument("--still", metavar="PNG", help="save a picture instead")
    ap.add_argument("--clip", metavar="MP4", help="save a clip instead")
    ap.add_argument("--at", type=float, default=20, help="seconds in, for --still and --clip")
    ap.add_argument("--seconds", type=float, default=30, help="how long, for --clip")
    ap.add_argument("--size", default="192x54", help="columns by rows, for --still and --clip")
    a = ap.parse_args(argv)
    if not all(math.isfinite(v) and v > 0 for v in (a.day, a.fps)):
        ap.error("--day and --fps must be finite and positive")
    if a.panes is not None and a.panes < 1:
        ap.error("--panes must be positive")
    for e in a.egg or ():
        if e not in EGGS:
            ap.error(f"no such thing as {e!r} (see --spoilers)")
    if a.visitors:
        print("\n".join(f"{key:<12} {spec.name}" for key, spec in SPECIES.items()))
        return 0
    if a.log:
        print(listing(Logbook(default_book())))
        return 0
    if a.spoilers:
        print("\n".join(f"{e.id:<12} {e.title}" for e in EGGS.values()))
        return 0
    if a.still or a.clip:
        if not re.fullmatch(r"[1-9]\d*[xX][1-9]\d*", a.size):
            ap.error("--size must be columns by rows, like 192x54")
        a.no_log = True
        return film(a)
    if a.play:
        rest = [x for x in (argv if argv is not None else sys.argv[1:]) if x != "--play"]
        return play(rest)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        ap.error("this wants a terminal (or --play, --still, --clip)")
    return App(a).run()
