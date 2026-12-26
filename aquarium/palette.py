"""Astra: phosphor, oxidised copper and amber. The same colours as the desktop (arch-config, common/Theme.js)."""


def rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(float(int(h[i:i + 2], 16)) for i in (0, 2, 4))


BG = rgb("02090a")
PANEL = rgb("0f2123")
LINE = rgb("20403e")
FAINT = rgb("264642")
DIM = rgb("80a5a0")
MID = rgb("a2c4be")
TEXT = rgb("e1f7ef")
GREEN = rgb("72f8af")
CYAN = rgb("6ae5db")
CYANSOFT = rgb("81dbcc")
BLUE = rgb("70a9d4")
PURPLE = rgb("8abccf")
YELLOW = rgb("ffd595")
AMBER = rgb("ffad72")
ORANGE = rgb("ff9c52")
RED = rgb("ff7167")
WHITE = rgb("ffffff")
MONO = "Maple Mono NF"


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def scale(a, k):
    return tuple(x * k for x in a)
