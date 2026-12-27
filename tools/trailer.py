#!/usr/bin/env python3
"""KAIA // AQUARIUM, a one-minute trailer cut on the beat of a tune played on the
instruments of KAIA's login intro (~/github/arch-config/kaia-desktop/intro/cracktro.py).

The tank shots use fixed seeds and the field guide uses the fish's animated sprites.
The air stones dance to the tune, as they do on the desktop.

    python3 tools/trailer.py --sheet out.png 3,9.5,27   frames at those seconds, as one picture
    python3 tools/trailer.py --wav out.wav              the music alone
    python3 tools/trailer.py --out out.mp4              3840x2160, 60 fps, with the music
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent.parent
INTRO = Path(os.environ.get("KAIA_INTRO", Path.home() / "github" / "arch-config" / "kaia-desktop" / "intro"))
sys.path[:0] = [str(HERE), str(INTRO)]
import cracktro as C                                    # noqa: E402
from aquarium import palette as P                       # noqa: E402
from aquarium.eggs import EGGS                          # noqa: E402
from aquarium.fishes import BETTAS                      # noqa: E402
from aquarium.species import SPECIES                    # noqa: E402
from aquarium.screen import Canvas                      # noqa: E402
from aquarium.shot import Shooter, font                 # noqa: E402
from aquarium.world import World                        # noqa: E402

W, H, FPS, SR = 3840, 2160, 60, C.SR
C.BPM, C.BEAT, C.BAR, C.STEP = 120, .5, 2.0, .125       # her instruments, at this tune's pace
BAR, STEP = 2.0, .125
SUMMER = time.struct_time((2026, 6, 10, 15, 20, 30, 2, 161, 1))

# Sections, in bars.
OPEN, BUILD, MAIN, BREAK, FINAL, OUTRO, END = 2, 4, 6, 14, 16, 27, 30


def still(cx=96, cy=27, z=1.0):
    return lambda w, u: (cx, cy, z)


def drift(a, b):
    """From one (x, y, zoom) to another over the shot."""
    def cam(w, u):
        k = u * u * (3 - 2 * u)
        return tuple(p + (q - p) * k for p, q in zip(a, b))
    return cam


def shot(b0, b1, say="", eggs=(), warm=10, lead=0.0, phase=.5, seed=5, cam=None, *,
         guest=None, betta=None, solo=False, tempo=1.0):
    """Times are bars in the score. Warm up the tank, then give the action a lead in seconds."""
    return SimpleNamespace(b0=b0, b1=b1, say=say, eggs=eggs, warm=warm, lead=lead, phase=phase,
                           seed=seed, cam=cam or still(), guest=guest, betta=betta, solo=solo, tempo=tempo)


SHOTS = [
    shot(0, 2, "i was going to get one fish.", guest="halfmoon", solo=True, seed=8, lead=9.5, cam="visitor"),
    shot(2, 4, "maybe two.", betta="rose", seed=13, phase=.39, cam=drift((95, 25, 1.18), (96, 27, 1))),
    shot(4, 6, cam="guide"),
    shot(6, 7, "blue snakeskin discus", guest="discus", solo=True, seed=3, lead=9.2, cam="visitor"),
    shot(7, 8, "fantail goldfish", guest="goldfish", solo=True, seed=9, lead=10.5, cam="visitor"),
    shot(8, 10, "the reflection blinked first.", ("mirror",), lead=3.25, seed=5, betta="delta", solo=True,
         cam=drift((96, 23, 1.8), (96, 23, 2.15))),
    shot(10, 11, "en garde.", ("duel",), lead=2, seed=7, solo=True, cam=still(96, 24, 2.35)),
    shot(11, 12.5, "port forwarding", ("warp",), lead=4.5, seed=5, solo=True, cam=still(96, 24, 1.4)),
    shot(12.5, 14, "she brought the kids.", ("fryday",), lead=6, seed=2, phase=.72, solo=True,
         cam=drift((119, 19, 2.35), (62, 19, 2.35))),
    shot(14, 16, "the night shift", ("jellies",), lead=13, phase=.95, seed=3, solo=True,
         cam=drift((101, 32, 1.8), (101, 24, 1.8))),
    # Match the disco's 124 bpm and the sequencer's five steps per second to the score.
    shot(16, 18, "this is after hours. i'm kaia.", ("afterhours",), lead=10, phase=.89,
         seed=4, tempo=C.BPM / 124, cam=drift((96, 26, 1), (96, 22, 1.2))),
    shot(18, 20, eggs=("strudel",), lead=3.2, phase=.84, seed=11, tempo=1 / (5 * STEP),
         solo=True, cam=still(96, 39, 2.8)),
    shot(20, 21, "roll for initiative", ("knight",), lead=3.35, seed=11, solo=True, cam=still(105, 46, 3.4)),
    shot(21, 22, "they took the snail.", ("abduction",), lead=6.15, phase=.02, seed=4, solo=True,
         cam=still(67, 10, 2.75)),
    shot(22, 23, eggs=("puff",), lead=.1, seed=2, cam="puffer"),
    shot(23, 25, eggs=("receipt",), lead=1.3, seed=1, solo=True, cam="machine"),
    shot(25, 27, "i didn't teach them that.", ("signature",), lead=1.6, phase=.9, seed=8,
         cam=drift((96, 24, 1.15), (96, 21, 1.55))),
]


# ═══ The music ══════════════════════════════════════════════════════

# B flat, C, D minor, F; then B flat, C, A minor, D minor. (F major, so her scale fits it.)
CHORD = {"Bb": (34, [58, 62, 65, 69]), "C": (36, [60, 64, 67, 74]), "Dm": (38, [57, 62, 65, 69]), "F": (41, [57, 60, 65, 72]),
         "Am": (33, [57, 60, 64, 72]), "Gm": (31, [58, 62, 67, 70]), "A": (33, [57, 61, 64, 73])}
ROUND = ["Bb", "C", "Dm", "F", "Bb", "C", "Am", "Dm"]
MEL = [[(0, 77, 3), (3, 74, 3), (6, 77, 2), (8, 81, 6), (14, 79, 2)], [(0, 79, 4), (4, 76, 4), (8, 72, 6), (14, 74, 2)],
       [(0, 77, 3), (3, 74, 3), (6, 77, 2), (8, 84, 4), (12, 81, 4)], [(0, 81, 6), (6, 79, 2), (8, 77, 4), (12, 76, 4)],
       [(0, 86, 4), (4, 84, 2), (6, 81, 2), (8, 84, 4), (12, 81, 4)], [(0, 79, 3), (3, 76, 3), (6, 79, 2), (8, 84, 8)],
       [(0, 81, 3), (3, 76, 3), (6, 81, 2), (8, 88, 4), (12, 84, 4)], [(0, 86, 10), (10, 84, 2), (12, 81, 4)]]
BASS = [(0, 0, 3), (3, 12, 1), (4, 0, 2), (6, 0, 2), (8, 12, 2), (10, 0, 2), (12, 7, 2), (14, 12, 2)]


def chord(bar):
    if BREAK <= bar < FINAL:
        return ("Gm", "A")[bar - BREAK]
    if bar >= OUTRO:
        return "Dm"
    return ROUND[(bar - MAIN) % 8] if bar < BREAK else ROUND[(bar - FINAL) % 8]


def bubble(note, dur=.09):
    """A bubble: a note that slides up as it goes."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = C.n2f(note) * (1 + 2.6 * (t / dur) ** 2)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * np.clip(t / dur, 0, 1)) ** .7 * np.exp(-t / dur)


def saucer(dur=2.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * np.cumsum(620 + 130 * np.sin(2 * np.pi * 6 * t)) / SR) * np.minimum(1, np.minimum(t / .2, (dur - t) / .3))


def compose() -> np.ndarray:
    ns = int(END * BAR * SR)
    chans = {c: np.zeros((2, ns)) for c in ("drums", "bass", "seq", "lead")}
    send, kicks, r = np.zeros((2, ns)), [], np.random.default_rng(20)
    at = lambda bar, step=0.0: bar * BAR + step * STEP

    def add(c, t0, sig, gain=1.0, pan=0.0, rev=0.0):
        i = int(round(t0 * SR))
        if i < 0 or i >= ns:
            return
        s = sig[:ns - i] * gain
        a = (pan + 1) * math.pi / 4
        for k, g in ((0, math.cos(a)), (1, math.sin(a))):
            chans[c][k, i:i + len(s)] += s * g
            if rev:
                send[k, i:i + len(s)] += s * g * rev

    groove = lambda b: MAIN <= b < BREAK or FINAL <= b < OUTRO
    for bar in range(OUTRO + 1):
        root, v = CHORD[chord(bar)]
        t0 = at(bar)
        last = bar == OUTRO
        n = int((3.2 if last else 1.2) * BAR * SR)
        tt = np.arange(n) / SR
        env = np.minimum(1, tt / (1.2 if bar == 0 else .3)) * (np.exp(-tt / 2.2) if last else np.clip((1.2 * BAR - tt) / (.2 * BAR), 0, 1))
        add("seq", t0, C.strings(v + [v[0] - 12], n) * env, .3 if not groove(bar) else .22, rev=.5)
        if bar >= OPEN and not last:                      # the arpeggio, left and right
            tones = [x + 12 for x in v]
            for s in range(16):
                y = C.blip(tones[(0, 2, 1, 3, 2, 1, 3, 2)[s % 8]] + (12 if s % 8 == 7 else 0), .2)
                add("seq", at(bar, s), y, (.13 if s % 4 else .18) * (.7 if BREAK <= bar < FINAL else 1), pan=(-.5, .5)[s % 2], rev=.3)
        for _ in range(int(r.integers(3, 6)) if not groove(bar) else 2):         # the tank
            add("seq", t0 + r.uniform(0, BAR), bubble(r.choice(v) + 12 * int(r.integers(1, 3)), r.uniform(.06, .13)), .16, pan=r.uniform(-.8, .8), rev=.5)
        if groove(bar) or bar == BUILD + 1:
            for s, off, ln in BASS:
                add("bass", at(bar, s), C.bass_note(root + off, ln * STEP, 900), .5)
        elif not last and bar >= OPEN:
            add("bass", t0, C.sub_note(root, BAR), .32)
        elif last:
            add("bass", t0, C.sub_note(root, 2 * BAR), .42)

        line, twin = [], False
        if groove(bar):
            line, twin = MEL[((bar - MAIN) if bar < BREAK else (bar - FINAL)) % 8], bar >= FINAL
        elif bar == BREAK:
            line = [(0, 82, 8), (8, 79, 8)]
        elif bar == BREAK + 1:
            line = [(0, 81, 8), (8, 85, 8)]
        elif last:
            line = [(0, 81, 4), (4, 86, 14)]
        prev = None
        for s, note, ln in line:
            y = C.lead_note(note, ln, prev)
            prev = note
            g = .32 if groove(bar) else .22
            add("lead", at(bar, s), y, g, rev=.28)
            add("lead", at(bar, s + 3), y, g * .3, pan=.55, rev=.3)
            add("lead", at(bar, s + 6), y, g * .12, pan=-.55, rev=.3)
            if twin:
                add("lead", at(bar, s), C.lead_note(C.third_below(note), ln), g * .4, pan=-.25, rev=.25)
                add("seq", at(bar, s), C.bell(note + 12), .09, pan=.3, rev=.5)
        for b, s, a, b2 in ((3, 0, 57, 53), (BREAK, 0, 58, 55), (OUTRO, 6, 57, 50)):      # her name
            if b == bar:
                y = C.say_kaia(a, b2)
                add("lead", at(bar, s), y, .4, rev=.3)
                add("lead", at(bar, s + 4), y, .14, pan=.5, rev=.4)

        kd, sn, hats, opens, roll = [], [], [], [], []
        if bar == BUILD:
            kd, hats = [0, 4, 8, 12], range(0, 16, 2)
        elif bar == BUILD + 1:
            kd, hats, roll = [0, 4, 8, 12], range(16), [(s, .3 + .09 * (s - 8)) for s in range(8, 16)]
        elif groove(bar):
            kd, sn, hats = [0, 4, 8, 12] + ([14] if bar % 2 else []), [4, 12], range(16)
            opens = [2, 6, 10, 14] if bar >= FINAL else []
        elif bar == BREAK + 1:
            kd, hats, roll = [0, 4, 8, 12], range(16), [(s, .25 + .05 * s) for s in range(16)]
        elif last:
            kd = [0]
        for s in kd:
            add("drums", at(bar, s), C.kick(), .6)
            kicks.append(at(bar, s))
        for s in sn:
            add("drums", at(bar, s), C.snare(), .25, rev=.2)
            add("drums", at(bar, s), C.clap(), .2, pan=.05, rev=.25)
        for s in hats:
            add("drums", at(bar, s), C.hat(), .065 if s % 4 == 2 else .04, pan=-.3)
        for s in opens:
            add("drums", at(bar, s), C.hat(True), .1, pan=.3)
        for s, vel in roll:
            add("drums", at(bar, s), C.snare(), .22 * vel, rev=.2)
        if bar in (MAIN, MAIN + 4, BREAK, FINAL, FINAL + 4, FINAL + 8, OUTRO):
            add("drums", t0, C.crash(), .14, pan=.25, rev=.3)
        if bar in (OPEN - 1, BUILD + 1, BREAK + 1, OUTRO - 1):
            add("seq", t0, C.riser(BAR), .1, rev=.3)

    # What is on the screen, where it is on the screen.
    for s in SHOTS:
        if "abduction" in s.eggs:
            add("lead", at(s.b0), saucer(), .09, pan=-.2, rev=.3)
        if "duel" in s.eggs:
            add("lead", at(s.b0, 8), C.bell(93), .25, rev=.55)
        if "warp" in s.eggs:
            for j in range(6):
                add("seq", at(s.b0, 9 + j), bubble(72 + j * 2), .18, pan=(j - 2.5) / 3, rev=.4)
        if "puff" in s.eggs:
            add("lead", at(s.b0), bubble(50, .26), .42, rev=.35)
        if "receipt" in s.eggs:
            for j in range(4, 11):
                add("seq", at(s.b0) + j / 2.8 - s.lead, C.blip(84, .034), .095, pan=.2)

    add("seq", at(END) - .75, C.power_off(), .3)

    duck = np.ones(ns)
    shape = 1 - .5 * np.exp(-np.arange(int(.25 * SR)) / SR / .09)
    for tk in kicks:
        i = int(tk * SR)
        j = min(ns, i + len(shape))
        duck[i:j] = np.minimum(duck[i:j], shape[:j - i])
    for c in ("bass", "seq"):
        chans[c] *= duck
    n = int(2.2 * SR)
    wet, tt, g = np.zeros((2, ns)), np.arange(n) / SR, np.random.default_rng(2026)
    for k in range(2):
        ir = g.normal(0, 1, n) * np.exp(-tt * 2.8)
        wet[k] = fftconvolve(send[k], ir / np.sqrt((ir ** 2).sum()))[:ns]
    out = sum(chans.values()) + wet * .55
    # Under water until it starts, and again at night.
    x = np.arange(ns) / SR / BAR
    fc = np.interp(x, [0, OPEN, BUILD, MAIN - .1, MAIN, BREAK, BREAK + .05, BREAK + 1, FINAL - .1, FINAL], [420, 700, 1200, 5000, 20000, 20000, 900, 900, 6000, 20000])
    wetter = np.stack([C.sweep_lowpass(out[k], np.minimum(fc, 18000)) for k in range(2)])
    k = np.clip((fc - 9000) / 9000, 0, 1)
    out = out * k + wetter * (1 - k) * 1.25
    cut = int((at(END) - .3) * SR)
    out[:, cut:] *= np.exp(-np.arange(ns - cut) / SR / .1)
    out = np.tanh(out * 1.2) / np.tanh(1.2)
    return (out * (.86 / np.abs(out).max())).astype(np.float32)


def write_wav(path, audio):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((np.clip(audio.T, -1, 1) * 32767).astype("<i2").tobytes())


def levels(audio, bars=22):
    """What cava would say, 60 times a second."""
    mono, n = audio.mean(0), 4096
    edges = np.geomspace(50, 11000, bars + 1)
    freq = np.fft.rfftfreq(n, 1 / SR)
    pick = [np.nonzero((freq >= a) & (freq < max(b, a + SR / n)))[0] for a, b in zip(edges, edges[1:])]
    out = np.zeros((int(len(mono) / SR * FPS) + 2, bars), np.float32)
    pad = np.pad(mono, (n // 2, n))
    for i in range(len(out)):
        s = np.abs(np.fft.rfft(pad[int(i * SR / FPS):][:n] * np.hanning(n)))
        out[i] = [s[p].max() for p in pick]
    out *= np.linspace(1, 3.2, bars)
    out = (out / np.percentile(out, 98.5, axis=0).clip(1e-3)) ** .8
    for i in range(1, len(out)):
        out[i] = np.maximum(out[i], out[i - 1] * .86)
    return np.clip(out, 0, 1)


# ═══ Pictures ═══════════════════════════════════════════════════════

INK = {k: tuple(round(v) for v in getattr(P, k)) for k in ("GREEN", "TEXT", "DIM", "MID", "BG")}

@lru_cache(8)
def shooter(cw):
    return Shooter(cw, 2 * cw)


def look(c, cx, cy, z, zmax):
    """The canvas through a camera: `cx`, `cy` in cells is the middle, `z` 1 is a 192 by 54 screen."""
    cw = math.ceil(20 * zmax)
    vw, vh = 192 / z, 54 / z
    x0, y0 = min(max(cx - vw / 2, 0), max(0, c.w - vw)), min(max(cy - vh / 2, 0), max(0, c.h - vh))
    a, b = int(x0), int(y0)
    e, f = min(c.w, math.ceil(x0 + vw) + 1), min(c.h, math.ceil(y0 + vh) + 1)
    part = SimpleNamespace(ch=c.ch[b:f, a:e], fg=c.fg[b:f, a:e], bg=c.bg[b:f, a:e])
    pixels = shooter(cw).array(part)
    box = ((x0 - a) * cw, (y0 - b) * 2 * cw, (x0 - a + vw) * cw, (y0 - b + vh) * 2 * cw)
    if abs(box[2] - box[0] - W) < 1:
        i, j = round(box[0]), round(box[1])
        return np.ascontiguousarray(pixels[j:j + H, i:i + W])
    im = Image.fromarray(pixels)
    box = (box[0], box[1], min(box[2], im.width), min(box[3], im.height))
    return np.asarray(im.resize((W, H), Image.BICUBIC, box=box)).copy()


def caption(img, words, since, left, top=False):
    """Typed on a line of shade, clear of the action, gone just before the cut."""
    if not words or since < .1 or left < .08:
        return
    f = font(100)
    shown = words[:max(0, int((since - .1) * 34))]
    cell = f.getlength("M")
    x, y, wide = 110, 125 if top else H - 250, int(cell * (len(words) + 3) + 50)
    img[y - 20:y + 135, x - 30:x - 30 + wide] //= 4
    im = Image.fromarray(img[y - 20:y + 135, x - 30:x - 30 + wide])
    d = ImageDraw.Draw(im)
    text = "> " + shown
    d.text((30, 10), ">", INK["GREEN"], f, features=["-calt", "-liga"])
    d.text((30 + 2 * cell, 10), shown, INK["TEXT"], f, features=["-calt", "-liga"])
    if since % .5 < .28:
        d.rectangle((30 + cell * len(text) + 6, 22, 30 + cell * (len(text) + 1) - 4, 126), INK["GREEN"])
    img[y - 20:y + 135, x - 30:x - 30 + wide] = np.asarray(im)


class Guide:
    """The two rows of the field guide light up in pairs as the drums come in."""

    def __init__(self):
        self.c = Canvas(192, 54)
        self.fish = [(key, SPECIES[key].build(1.0)) for key in BETTAS]
        y, x = np.mgrid[:18, :36]
        self.light = np.exp(-((x - 17) / 14) ** 2 - ((y - 8) / 10) ** 2)[..., None]

    def frame(self, i, seen=True):
        if not seen:
            return
        c, t = self.c, i / FPS
        c.clear(P.BG)
        c.text(4, 2, "KAIA // AQUARIUM", P.GREEN)
        c.text(25, 2, "FIELD GUIDE", P.TEXT)
        c.text(173, 2, "BETTAS  //  10", P.MID)
        for j, (key, fish) in enumerate(self.fish):
            row, col = divmod(j, 5)
            x, y = 4 + col * 37, 6 + row * 21
            age = t - col * .375 - row * .125
            k = np.clip(age * 6, 0, 1)
            strength = .4 + .6 * k
            c.bg[y:y+18, x:x+36] = strength * (P.PANEL + self.light * (1, 24, 32))
            if age < 0:
                continue
            facing = 1 if col < 2 or (col == 2 and row == 0) else -1
            pic = fish.picture(t * SPECIES[key].beat + j * .19, facing)
            c.stamp(pic, x + (36 - fish.w) // 2, y + (16 - fish.h) // 2,
                    alpha=k, clip=(x, y, x + 36, y + 16))
            c.text(x + (36 - len(key)) // 2, y + 16, key, P.GREEN, alpha=k)
        c.text(4, 50, ":visit crown", P.AMBER)
        c.text(19, 50, "invite a copper crowntail", P.MID)
        c.text(160, 50, "--tour    meet every visitor", P.GREEN)
        return shooter(20).array(c)


@lru_cache(4)
def big(words, high):
    """Words as cells: how much of each is covered."""
    f = font(high * 40)
    box = f.getbbox(words)
    im = Image.new("L", (box[2] - box[0] + 40, box[3] - box[1] + 40))
    ImageDraw.Draw(im).text((20 - box[0], 20 - box[1]), words, 255, f, features=["-calt", "-liga"], stroke_width=high)
    wide = round(im.width / im.height * high * 2)
    return np.asarray(im.resize((wide, high), Image.BOX), np.float32) / 255


FLICKER = [3, 2, 2, 4, 1, 3, 6]             # the title comes on like the neon: frames on, off, on


def lit(frame):
    on = True
    for n in FLICKER:
        if frame < n:
            return on
        frame -= n
        on = not on
    return True


def title(c, t):
    c.bg *= .31
    c.fg *= .25
    ramp = " .:-=+*#%@"
    y = 9
    k = 1.0 if lit(int(t * FPS)) else .2
    for words, high in (("KAIA", 13), ("AQUARIUM", 11)):
        m = big(words, high)
        h, w = m.shape
        x = (c.w - w) // 2
        yy, xx = np.nonzero(m > .16)
        v = m[yy, xx]
        a = np.float32(P.CYAN) if words == "KAIA" else np.float32(P.GREEN)
        b = np.float32((255, 110, 200)) if words == "KAIA" else np.float32(P.CYAN)
        g = (xx / w)[:, None]
        wob = 1 + .16 * np.sin(xx * .14 - t * 4 + yy * .3)[:, None]
        col = (a * (1 - g) + b * g) * k * wob
        X, Y = xx + x, yy + y
        c.bg[Y, X] = c.bg[Y, X] * (1 - v[:, None] * .75) + col * v[:, None] * .47
        c.fg[Y, X] = np.clip(col * 1.1, 0, 255)
        c.ch[Y, X] = [ord(ramp[min(9, int(q * 9.99))]) for q in v]
        y += high + 2


class Take:
    """One shot, from its first frame to its last."""

    def __init__(self, s, lev):
        self.s, self.lev = s, lev
        w = self.w = World(192, 54, seed=s.seed, phase=s.phase, now=lambda: SUMMER, betta=s.betta)
        w.visitors.next_at = w.eggs.next_at = w.eggs.feed_at = 1e9
        self.c = Canvas(192, 54)
        if s.solo:  # Clear the foreground for a single visitor or the computer.
            w.fish.clear()
            w.schools.clear()
            w.loaches.clear()
        for _ in range(round(s.warm * 20)):
            w.step(.05)
        if s.guest:
            w.visitors.invite(s.guest)
        if s.cam == "machine":
            w.machine.next("face")
        for e in s.eggs:
            if not w.eggs.start(e):
                raise ValueError(f"could not stage {e}")
        for tick in range(round(s.lead * 20)):
            if "jellies" in s.eggs and tick == round((s.lead - 3) * 20):
                w.eggs.start("meteor")
            w.step(.05)
        self.eye = None

    def camera(self, u):
        w, cam = self.w, self.s.cam
        if callable(cam):
            return cam(w, u)
        if cam == "machine":
            x, y = w.tank.machine
            return x + 15, y - 1, 2.55
        if cam == "visitor":
            f = w.visitors.current
            return f.x + f.face * (8 - 12 * u), f.y + 1.0, 2.8
        if cam != "puffer":
            raise ValueError(f"unknown camera {cam}")
        f = next(f for f in w.fish if f.name == "puffer")
        at = (f.x, f.y - 1)
        self.eye = at if self.eye is None else tuple(p + (q - p) * .06 for p, q in zip(self.eye, at))
        return (*self.eye, 3.1)

    def frame(self, i, seen=True):
        s, w = self.s, self.w
        since, dur = i / FPS, (s.b1 - s.b0) * BAR
        w.levels = self.lev[round(s.b0 * BAR * FPS) + i]
        w.step(s.tempo / FPS)
        w.draw(self.c)
        cx, cy, z = self.camera(since / dur)
        if not seen:
            return
        zmax = max(self.camera(0)[2], self.camera(1)[2]) if callable(s.cam) else z
        if s.b0 == 0 and since < .55:
            fade = .25 + .75 * math.sin(since * math.pi / 1.1)
            self.c.fg *= fade
            self.c.bg *= fade
        img = look(self.c, cx, cy, z, zmax)
        caption(img, s.say, since, dur - since, top="knight" in s.eggs)
        return img


def end_frame(take, t, seen=True):
    w = take.w
    w.levels = take.lev[min(int((OUTRO * BAR + t) * FPS), len(take.lev) - 1)]
    w.step(1 / FPS)
    w.draw(take.c)
    if not seen:
        return None
    title(take.c, t)
    img = look(take.c, 96, 27, 1.0, 1.0)
    im = Image.fromarray(img[1500:1900])
    d, f = ImageDraw.Draw(im), font(84)
    cell = f.getlength("M")
    for i, (s, col, at) in enumerate((("an ASCII screensaver for the KAIA desktop", INK["TEXT"], .6), (f"{len(SPECIES)} visitors. {len(EGGS)} secrets. still deciding on fish.", INK["MID"], 1.5))):
        d.text(((W - cell * len(s)) / 2, 30 + i * 140), s[:max(0, int((t - at) * 36))], col, f, features=["-calt", "-liga"])
    img[1500:1900] = np.asarray(im)
    tau = t - ((END - OUTRO) * BAR - .75)
    if tau > 0:                                                # a CRT switching off
        out = np.zeros_like(img)
        if tau < .16:
            hh = max(8, int(H * (1 - (tau / .16) ** 2)))
            out[(H - hh) // 2:(H - hh) // 2 + hh] = np.clip(img[np.linspace(0, H - 1, hh).astype(int)] * 1.6 + 30, 0, 255)
        elif tau < .32:
            ww = max(8, int(W * (1 - (tau - .16) / .16)))
            out[H // 2 - 4:H // 2 + 4, (W - ww) // 2:(W + ww) // 2] = INK["TEXT"]
        img = out
    return img


def pieces():
    """(frames, a maker of one frame at a time) for each part, in order."""
    if SHOTS[0].b0 != 0 or SHOTS[-1].b1 != OUTRO or any(a.b1 != b.b0 for a, b in zip(SHOTS, SHOTS[1:])):
        raise ValueError("the shot list must cover the score up to the title without gaps or overlaps")
    for s in SHOTS:
        yield round((s.b1 - s.b0) * BAR * FPS), lambda lev, s=s: Guide().frame if s.cam == "guide" else Take(s, lev).frame

    def end(lev):
        take = Take(shot(OUTRO, END, phase=.45, seed=21, warm=30), lev)
        return lambda i, seen=True: end_frame(take, i / FPS, seen)
    yield round((END - OUTRO) * BAR * FPS), end


def film(job):
    k, lev, folder, crf = job
    n, make = list(pieces())[k]
    out = Path(folder) / f"{k:02d}.mp4"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-filter_threads", "1", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                            "-tune", "animation", "-threads", "3", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            "-color_range", "tv", str(out)], stdin=subprocess.PIPE)
    frame = make(lev)
    for i in range(n):
        enc.stdin.write(memoryview(frame(i)))
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"ffmpeg failed on part {k}")
    print(f"part {k} done", flush=True)
    return out


def tile(job):
    k, lev, wants = job
    frame, out, i = list(pieces())[k][1](lev), [], 0
    for want in wants:
        while i <= want:
            img = frame(i, i == want)
            i += 1
        out.append(Image.fromarray(img).resize((960, 540), Image.LANCZOS))
    return out


def finish(folder, parts, out):
    """All the parts and tune.wav live beside the list, even for a relative output path."""
    playlist = folder / "list.txt"
    playlist.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", str(playlist), "-i", str(folder / "tune.wav"),
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "volume=-2.8dB", "-c:a", "aac", "-b:a", "320k",
        "-metadata", "title=KAIA // AQUARIUM", "-movflags", "+faststart", str(out),
    ], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", nargs=2, metavar=("PNG", "SECONDS"), help="SECONDS may be `all`: late in every shot")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--crf", type=int, default=15)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    audio = compose()
    lev = levels(audio)
    counts = [n for n, _ in pieces()]
    starts = np.cumsum([0, *counts])
    if a.wav:
        write_wav(a.wav, audio)
        print(a.wav, f"{audio.shape[1] / SR:.1f}s")
    if a.sheet:
        at = [(s + n * .8) / FPS for s, n in zip(starts, counts)] if a.sheet[1] == "all" else sorted(map(float, a.sheet[1].split(",")))
        jobs = {}
        for t in at:
            k = int(np.searchsorted(starts, t * FPS, side="right") - 1)
            jobs.setdefault(k, []).append(int(t * FPS - starts[k]))
        with ProcessPoolExecutor(a.jobs) as pool:
            tiles = [im for some in pool.map(tile, [(k, lev, v) for k, v in jobs.items()]) for im in some]
        cols = 3
        sheet = Image.new("RGB", (960 * cols, 540 * -(-len(tiles) // cols)))
        for i, im in enumerate(tiles):
            sheet.paste(im, (i % cols * 960, i // cols * 540))
        sheet.save(a.sheet[0])
    if a.out:
        with tempfile.TemporaryDirectory(dir=a.out.resolve().parent) as d:
            write_wav(Path(d) / "tune.wav", audio)
            order = sorted(range(len(counts)), key=lambda k: -counts[k])
            with ProcessPoolExecutor(a.jobs) as pool:
                parts = sorted(pool.map(film, [(k, lev, d, a.crf) for k in order]))
            finish(Path(d), parts, a.out)
        print(a.out)


if __name__ == "__main__":
    main()
