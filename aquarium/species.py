"""The visitors' field guide. Build only the one swimming through the tank."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from .fishes import (
    BETTAS,
    PECTORAL,
    Kind,
    band,
    betta,
    curve,
    edge,
    fin,
    mixed,
    rgb,
    scales,
    thread,
    through,
)


def tail(height, outline, colours, rays=7, **kw):
    return fin(lambda p: (.97 + 0 * p, height * (2 * p - 1)), through(outline),
               colours, rays=rays, solid=.85, sway=.78, n=170, m=88, **kw)


def fork(size, colours):
    return tail(.07, [(1 + size, -size * .8), (1 + size * .82, -size * .38),
                      (1 + size * .45, 0), (1 + size * .82, size * .38),
                      (1 + size, size * .8)], colours, ripple=.024, scallop=.04)


def sail(profile, start, end, tips, colours, **kw):
    sign = -1 if tips[0][1] < 0 else 1
    return fin(edge(curve(profile, round_nose=True), start, end, sign), through(tips), colours, solid=.81, **kw)


def paddle(colours, x=.3, reach=.2):
    return fin(lambda p: (x + p * .04, .025 + p * .06),
               through([(x + reach, -.03), (x + reach * 1.12, .085), (x + reach * .7, .16)]),
               colours, rays=4, ripple=.023, material=PECTORAL)


def discus(k):
    outline = [(0, 0), (.09, .22), (.27, .38), (.48, .45), (.69, .4), (.84, .26), (1, .105)]
    ink, turquoise, sunset = map(rgb, ("134889", "52fff4", "ff593c"))

    def skin(u, v):
        maze = np.sin(30 * u + 1.8 * np.sin(7 * v)) + np.cos(13 * v + 1.8 * np.sin(14 * u))
        c = mixed(ink, turquoise, .72 + maze * .47)
        c = mixed(c, sunset, band(maze, 0, .87, .14))
        return mixed(c, ink, band(u, .15, .085) * .85)

    fins = [tail(.105, [(1.08, -.23), (1.29, -.19), (1.33, 0), (1.29, .19), (1.08, .23)],
                 (ink, sunset), ripple=.018)]
    for side in (-1, 1):
        arc = [(.2, .33), (.43, .53), (.69, .55), (.94, .4), (1, .19)]
        fins.append(sail(outline, .14, .95, [(x, y * side) for x, y in arc], (ink, turquoise),
                         rays=15, bow=.035, ripple=.028))
    return Kind(18 * k, outline, outline, skin, fins, [paddle((turquoise, sunset))],
                eye=(.145, -.06, .045), iris="ff471a", beat=.58, pattern="discus")


def guppy(k):
    back = [(0, 0), (.12, .115), (.32, .175), (.55, .16), (.82, .075), (1, .055)]
    belly = [(0, 0), (.12, .115), (.37, .21), (.61, .12), (.85, .065), (1, .055)]
    blue, teal, gold, fire = map(rgb, ("243199", "44ffdf", "ffcf43", "fa421a"))

    def skin(u, v):
        c = mixed(teal, blue, u * 1.2)
        spots = np.cos(26 * u + v) + np.sin(6 * v)
        return mixed(c, gold, (spots - .42) * 3)

    fan = tail(.06, [(1.84, -.56), (2.0, -.33), (2.08, 0), (2, .33), (1.84, .56)],
               (gold, fire), rays=10, ripple=.06)
    spots = np.cos(25 * fan.x + 3 * fan.y) * np.sin(26 * fan.y)
    fan.col = mixed(fan.col, blue, np.maximum((spots - .22) * 4, (fan.along - .84) * 9))
    flag = sail(back, .39, .72, [(.69, -.38), (1.12, -.34), (.98, -.19)], (blue, gold), ripple=.055)
    return Kind(11.5 * k, back, belly, skin, [fan, flag], [paddle((blue, teal))], beat=1.18)


def livebearer(k, sword):
    back = [(0, 0), (.18, .13), (.4, .178), (.58, .16), (.84, .08), (1, .065)]
    belly = [(0, 0), (.12, .1), (.36, .215), (.55, .18), (.8, .08), (1, .065)]
    dark, light, trim = map(rgb, ("ba261f", "ffbb39", "fff393") if sword else ("12596b", "5fffbd", "ffaa51"))

    def skin(u, v):
        c = mixed(dark, light, .56 - v * .44)
        if sword:
            return mixed(c, dark, band(v, -.06, .29, .12))
        dots = np.cos(u * 60 + v * 1.4) * np.cos(v * 10)
        return mixed(c, trim, dots * 1.7) * scales(u, v, 16, 3)[..., None]

    if sword:
        top = [(.52, -.42), (.72, -.37), (.72, -.17)]
        fan = [(1.39, -.26), (1.32, -.01), (1.34, .11), (1.91, .42), (1.27, .26)]
    else:
        top = [(.35, -.53), (.46, -.69), (.72, -.7), (1, -.59), (.91, -.29)]
        fan = [(1.32, -.29), (1.49, -.17), (1.49, .17), (1.32, .29)]
    flag = sail(back, .32, .79, top, (dark, trim), rays=11, ripple=.036, scallop=.17)
    if not sword:
        flag.col = mixed(flag.col, light, band(flag.along, .63, .09, .05))
    caudal = tail(.07, fan, (dark, trim), ripple=.02)
    if sword:
        caudal.col = mixed(caudal.col, rgb("33212b"), band(caudal.y - .46 * (caudal.x - 1), .04, .032))
    return Kind(16 * k, back, belly, skin, [flag, caudal], [paddle((light, trim))])


def goldfish(k):
    back = [(0, 0), (.05, .16), (.16, .27), (.38, .33), (.53, .32), (.86, .13), (1, .115)]
    belly = [(0, 0), (.1, .175), (.35, .31), (.56, .31), (.75, .21), (1, .09)]
    white, gold, red = map(rgb, ("ffefcb", "ff9721", "ff451d"))

    def skin(u, v):
        c = mixed(white, gold, .68 - .6 * v)
        c = mixed(c, red, (.37 - u - .09 * v + .045 * np.cos(14 * v)) * 16)
        return c * scales(u, v, 11, 3, .34)[..., None]

    fan = tail(.112, [(1.63, -.55), (1.77, -.32), (1.35, -.02), (1.81, .49), (1.44, .38)],
               (red, white), ripple=.069, bow=-.08)
    ribbon = tail(.08, [(1.3, -.34), (1.48, .07), (1.64, .65), (1.21, .38)], (gold, red), ripple=.08)
    flag = sail(back, .33, .76, [(.58, -.56), (.76, -.46), (.91, -.23)], (red, white), ripple=.046)
    vent = sail(belly, .41, .66, [(.52, .43), (.86, .57)], (gold, white), ripple=.06)
    return Kind(15 * k, back, belly, skin, [ribbon, fan, flag, vent], [paddle((red, white), reach=.29)],
                eye=(.139, -.035, .048), iris="ffe6ae", girth=.52, beat=.87, pattern="gold")


def barb(k):
    side = [(0, 0), (.12, .16), (.4, .29), (.6, .265), (.87, .1), (1, .06)]
    coal, fire, gold = map(rgb, ("1a1838", "ff3c26", "ffc756"))

    def skin(u, v):
        bars = band((u + .03 * v ** 2) % .265, .137, .104)
        return mixed(mixed(fire, gold, u * 9), coal, bars)

    flag = sail(side, .31, .61, [(.54, -.55), (.68, -.48), (.7, -.31)], (coal, fire))
    vent = sail(side, .57, .76, [(.73, .36), (.81, .26)], (gold, fire))
    return Kind(14 * k, side, side, skin, [fork(.43, (gold, fire)), flag, vent],
                [paddle((gold, fire))], iris="ffc444", pattern="angel")


def hatchet(k):
    back = [(0, 0), (.09, .043), (.38, .058), (.79, .087), (1, .047)]
    belly = [(0, 0), (.1, .26), (.35, .47), (.48, .46), (.64, .33), (.82, .135), (1, .047)]
    pearl, grey, blue = map(rgb, ("fff6d7", "62453c", "78eaff"))

    def skin(u, v):
        marble = np.sin(u * 23 + v * 2 + np.sin(v * 7))
        return mixed(mixed(pearl, grey, marble * (v > .2)), blue, band(v, .02, .26))

    wing = fin(lambda p: (.23 + p * .04, .03 * p), through([(.81, -.31), (.88, -.19), (.69, -.02)]),
               (blue, pearl), ripple=.043, material=PECTORAL)
    flag = sail(back, .64, .8, [(.83, -.23), (.89, -.14)], (grey, pearl))
    return Kind(14 * k, back, belly, skin, [fork(.35, (grey, pearl)), flag], [wing],
                eye=(.13, .048, .046), iris="84ffff", beat=.73)


def torpedo(k, shark):
    back = [(0, 0), (.12, .089), (.4, .16), (.72, .115), (.92, .07), (1, .055)]
    belly = [(0, 0), (.14, .087), (.34, .135), (.75, .09), (1, .055)]
    dark, light, trim = map(rgb, ("111531", "517692", "ff351d") if shark else ("113981", "76daff", "ffdf94"))

    def skin(u, v):
        if shark:
            return mixed(dark, light, np.exp(-((v + .52) / .46) ** 2))
        stripes = np.cos(11 * v + u * 3 + .38 * np.sin(12 * u))
        return mixed(dark, light, stripes * 2 + .6)

    peak = .54 if shark else .29
    dorsal = sail(back, .34, .63, [(.47, -peak), (.54, -peak * .67), (.7, -.21)], (dark, light), bow=-.035)
    lower = sail(belly, .51, .72, [(.7, .24), (.81, .21)], (dark, light))
    caudal = fork(.49 if shark else .38, (trim, rgb("ff9a66") if shark else light))
    return Kind((22 if shark else 15) * k, back, belly, skin, [caudal, dorsal, lower],
                [paddle((dark, light), reach=.24)], beat=1.14, iris="ffa557", pattern="shark" if shark else "zebra")


def rainbow(k):
    back = [(0, 0), (.08, .06), (.23, .22), (.43, .29), (.74, .21), (1, .08)]
    belly = [(0, 0), (.08, .06), (.33, .21), (.56, .24), (.8, .13), (1, .08)]
    blue, yellow, orange = map(rgb, ("436fff", "ffed49", "ff7216"))

    def skin(u, v):
        c = mixed(blue, rgb("55fff5"), v + .76)
        return mixed(c, mixed(orange, yellow, -.84 * v + .44), (u + .075 * v - .42) * 6) * scales(u, v, 14, 3, .33)[..., None]

    fins = [fork(.44, (orange, yellow)),
            sail(back, .29, .54, [(.49, -.42), (.61, -.33)], (blue, yellow)),
            sail(back, .54, .85, [(.68, -.4), (.98, -.27)], (orange, yellow)),
            sail(belly, .43, .86, [(.57, .34), (.96, .29)], (orange, yellow))]
    return Kind(17 * k, back, belly, skin, fins, [paddle((blue, yellow))], shine=.74)


def ribbonfish(k, ghost):
    # Two very different fish propelled by a wave along a long anal fin.
    back = [(0, 0), (.05, .064), (.21, .122), (.62, .077), (.93, .026), (1, .02)]
    belly = [(0, 0), (.09, .074), (.24, .105), (.77, .039), (1, .018)]
    night, ice, sky = map(rgb, ("131836", "d5faff", "77cfe6"))

    def skin(u, v):
        if ghost:
            white = np.maximum.reduce([band(u, .86, .045), band(u, .965, .049), band(v, -.85, .31) * (u < .35)])
            return mixed(night, ice, white)
        ribs = np.maximum(band(v, -.12, .18), band((u * 15 + v * .27) % 1, .5, .2))
        return mixed(sky * .45, ice, ribs)

    skirt = sail(belly, .17, .99, [(.21, .26), (.37, .267), (.7, .16), (.96, .06)],
                 (night if ghost else sky, ice), ripple=.034, rays=19)
    fins = [skirt]
    if not ghost:
        fins.append(fork(.32, (sky, ice)))
        fins += [thread([(.04, 0), (-.11, y), (-.23, 2 * y)], ice, .018, ripple=.029) for y in (-.065, .078)]
    return Kind((25 if ghost else 19) * k, back, belly, skin, fins, [paddle((night, sky), x=.19)],
                eye=(.092, -.01, .023), iris="b4ffff", beat=.22, pattern="knife" if ghost else "glass")


@dataclass(frozen=True)
class Species:
    name: str
    build: Callable[[float], Kind]
    depth: float       # preferred fraction of the water column
    speed: float       # columns per second
    beat: float        # beats per second


def betta_at_scale(k, style):
    return betta(15 * k, style)


SPECIES = {
    "discus": Species("Blue snakeskin discus", discus, .52, 7, .55),
    "guppy": Species("Mosaic guppy", guppy, .29, 12, 1.25),
    "sword": Species("Red swordtail", partial(livebearer, sword=True), .45, 10, .95),
    "molly": Species("Sailfin molly", partial(livebearer, sword=False), .36, 9, .89),
    "goldfish": Species("Fantail goldfish", goldfish, .58, 7.5, .79),
    "barb": Species("Tiger barb", barb, .48, 11, 1.08),
    "hatchet": Species("Marbled hatchetfish", hatchet, .07, 10, .76),
    "redtail": Species("Red-tailed black shark", partial(torpedo, shark=True), .75, 12, .88),
    "danio": Species("Zebra danio", partial(torpedo, shark=False), .2, 14, 1.25),
    "rainbow": Species("Boesemani rainbowfish", rainbow, .44, 10, .88),
    "knife": Species("Black ghost knifefish", partial(ribbonfish, ghost=True), .8, 8, .93),
    "glass": Species("Glass catfish", partial(ribbonfish, ghost=False), .56, 9, .97),
}
for style, (title, *_) in BETTAS.items():
    quick = style in ("plakat", "samurai", "spade")
    SPECIES[style] = Species(title + " betta", partial(betta_at_scale, style=style),
                             .32, 10 if quick else 7.8, 1.03 if quick else .66)
