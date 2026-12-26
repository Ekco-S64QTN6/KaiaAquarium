"""The drawings. Every creature faces right here; the other way round is its mirror.

A drawing is its lines of characters and, under it, the same lines as colour keys. In a filled
drawing everything between the first and the last character of a line is body: it hides what is
behind it and gets a dark shade of the colour beside it (its edge stays clear unless it is `solid`). A `¤` is body with nothing drawn on it."""
from __future__ import annotations

import numpy as np

from . import palette as P

_MIRROR = str.maketrans("<>()[]{}/\\`'bdpq╱╲┌┐└┘╭╮╰╯", "><)(][}{\\/'`dbqp╲╱┐┌┘└╮╭╯╰")

# key: (colour, how much of it fills the body, or the fill itself, glows in the dark)
KEYS = {
    "w": (P.WHITE, .22, False), "s": (P.rgb("c3d6d2"), .42, False), "d": (P.rgb("7f9a97"), .22, False),
    "k": (P.rgb("4c5f5d"), .3, False), "g": (P.GREEN, .2, False), "G": (P.GREEN, .25, True),
    "c": (P.CYAN, .2, False), "C": (P.rgb("4ff3ff"), .3, True), "b": (P.BLUE, .24, False),
    "B": (P.rgb("3f7dff"), .28, True), "r": (P.RED, .24, False), "R": (P.rgb("ff4a48"), .3, True),
    "o": (P.ORANGE, .26, False), "O": (P.ORANGE, .3, True), "a": (P.AMBER, .24, False),
    "y": (P.YELLOW, .4, False), "Y": (P.YELLOW, .3, True), "p": (P.rgb("c58cff"), .24, False),
    "P": (P.rgb("c58cff"), .3, True), "m": (P.rgb("ff7ac0"), .24, False), "M": (P.rgb("ff7ac0"), .3, True),
    "n": (P.rgb("a9744c"), .3, False), "N": (P.rgb("6f4a33"), .34, False), "e": (P.WHITE, .1, True),
    "t": (P.TEXT, .16, False), "l": (P.LINE, .5, False), "f": (P.rgb("3d6b63"), .3, False),
    "x": (P.rgb("0b1c1d"), 1.0, False),
    # stripes, spots and eyes, on a body of some colour
    "1": (P.rgb("4a3a22"), (104.0, 88.0, 54.0), False), "2": (P.WHITE, (104.0, 88.0, 54.0), True),
    "3": (P.rgb("5a6b62"), (92.0, 100.0, 92.0), False), "4": (P.WHITE, (92.0, 100.0, 92.0), True),
    "5": (P.rgb("33502a"), (92.0, 104.0, 46.0), False), "6": (P.WHITE, (92.0, 104.0, 46.0), True),
}


class Sprite:
    """A drawing as arrays of cells."""
    __slots__ = ("w", "h", "dx", "dy", "ch", "fg", "fill", "glow", "filled", "_flip")

    def __init__(self, art, mask=None, default="t", filled=True, keys=None, solid=False):
        rows = art.strip("\n").split("\n") if isinstance(art, str) else art
        masks = (mask.strip("\n").split("\n") if isinstance(mask, str) else mask) or []
        K = {**KEYS, **(keys or {})}
        self.h, self.w = len(rows), max(map(len, rows))
        X, Y, C, F, B, G = [], [], [], [], [], []
        for y, row in enumerate(rows):
            m = masks[y] if y < len(masks) else ""
            on = [i for i, c in enumerate(row) if c != " "]
            if not on:
                continue
            key = next((m[i] for i in on if i < len(m) and m[i] != " "), default)
            for x in range(on[0], on[-1] + 1):
                c = row[x]
                k = m[x] if x < len(m) and m[x] != " " else (default if not masks else key)
                key = k
                if c == " " and not filled:
                    continue
                col, shade, glow = K[k]
                X.append(x); Y.append(y); C.append(32 if c in " ¤" else ord(c)); F.append(col); G.append(glow)
                B.append((np.nan,) * 3 if not filled else shade if isinstance(shade, tuple) else P.scale(col, shade))
        self.dx, self.dy = np.array(X), np.array(Y)
        if filled and not solid:
            # shade the inside only: a cell on the edge keeps the water behind its line
            body = np.zeros((self.h + 2, self.w + 2), bool)
            body[self.dy + 1, self.dx + 1] = True
            inside = body[1:-1, :-2] & body[1:-1, 2:] & body[:-2, 1:-1] & body[2:, 1:-1]
            B = np.where(inside[self.dy, self.dx][:, None], np.array(B), np.nan)
        self.ch, self.fg = np.array(C, np.uint32), np.array(F, np.float32)
        self.fill, self.glow, self.filled = np.array(B, np.float32), np.array(G), filled
        self._flip = None

    def flip(self) -> "Sprite":
        if self._flip is None:
            s = object.__new__(Sprite)
            s.w, s.h, s.dy, s.fg, s.fill, s.glow, s.filled = self.w, self.h, self.dy, self.fg, self.fill, self.glow, self.filled
            s.dx = self.w - 1 - self.dx
            s.ch = np.array([ord(chr(c).translate(_MIRROR)) for c in self.ch], np.uint32)
            s._flip = self
            self._flip = s
        return self._flip

    def tinted(self, colour, amount=1.0) -> "Sprite":
        s = object.__new__(Sprite)
        for a in ("w", "h", "dx", "dy", "ch", "glow", "filled"):
            setattr(s, a, getattr(self, a))
        c = np.asarray(colour, np.float32)
        lum = self.fg.mean(1, keepdims=True) / 200
        s.fg = self.fg * (1 - amount) + c * lum * amount
        s.fill = self.fill * (1 - amount) + c * .24 * amount
        s._flip = None
        return s


def frames(*pairs, **kw):
    return [Sprite(a, m, **kw) for a, m in pairs]


# ---------------------------------------------------------------- the two she can't choose between
NEON = frames((">=={°>", "rRCCes"), ("-=={°>", "rRCCes"), filled=False)
EMBER = frames((">{{o>", "ooaea"), ("-{{o>", "ooaea"), filled=False)
FRY = frames((">°", "ds"), ("-°", "ds"), filled=False)

# ---------------------------------------------------------------- the ones on the shortlist
ANGEL = frames((r"""
         _,/|
      ,-' : /
     /  : :(
 \-.'  :  : `-.
  } |  :  :  o \
 /-'.  :  : _.-'
     \  : :(
      `-. : \
         `'\|
""", """
         yydd
      yyy 1 y
     y  1 1y
 dddy  1  1 yyy
  d y  1  1  2 y
 dddy  1  1 yyyy
     y  1 1y
      yyy 1 y
         yydd
"""), (r"""
         _,/|
      ,-' : /
     /  : :(
 |-.'  :  : `-.
  } |  :  :  o \
 |-'.  :  : _.-'
     \  : :(
      `-. : \
         `'\|
""", """
         yydd
      yyy 1 y
     y  1 1y
 dddy  1  1 yyy
  d y  1  1  2 y
 dddy  1  1 yyyy
     y  1 1y
      yyy 1 y
         yydd
"""))

BETTA = frames((r"""
      _.-~~~~-._
  _.-~ ~  ~  ~  `-.____
 (  ~  ~ ~  ~ ~ ~  |  o`.
(  ~ ~  ~  ~ ~  ~  =     >
 (_  ~ ~  ~  ~ ~ __|___,'
   `~-._ ~ ~ _.-' `\\
        `~~~'
""", """
      PPPPPPPPPP
  ppPP P  P  P  PPbbbbb
 p  P  P P  P P P  b  ebb
p  P P  P  P P  P  m     b
 pp  P P  P  P P bbbbbbbb
   ppppp P P ppppp mm
        ppppp
"""), (r"""
       _.-~~~-._
  _.-~~  ~  ~   `-.____
 (~  ~  ~ ~  ~ ~   |  o`.
 (  ~  ~  ~ ~  ~   =     >
(__~  ~  ~  ~ ~  __|___,'
   `-~._ ~  ~_.-' `//
        `~~~'
""", """
       PPPPPPPPP
  ppPPP  P  P   PPbbbbb
 pP  P  P P  P P   b  ebb
 p  P  P  P P  P   m     b
pppP  P  P  P P  bbbbbbbb
   pppppp P  ppppp mm
        ppppp
"""))

GOURAMI = frames((r"""
     _,.--._
|\ ,'  :  : `-.
| X  :  :  :  o`>
|/ `._ :  : _.-'
      `-\-'`
         `-.
""", """
     oooaaaa
oo o  a  a aaa
o o  a  a  a  eaa
oo ooo a  a aaaa
      ooooo
         dd
"""), (r"""
     _,.--._
\\ ,'  :  : `-.
 |X  :  :  :  o`>
// `._ :  : _.-'
      `-/-'`
        `-.
""", """
     oooaaaa
oo o  a  a aaa
 oo  a  a  a  eaa
oo ooo a  a aaaa
      ooooo
        dd
"""))

CORY = frames((r"""
    /|__
|\_/:::¤`o.
|/ `----'"=
""", """
    ddss
sssd333ss4w
ss sssssddd
"""), (r"""
    /|__
\\_/:::¤`o.
//¤`----'"-
""", """
    ddss
sssd333ss4w
ss sssssddd
"""))

PUFFER = frames((r"""
  _.--._
>(: :¤O `>
  `-..-'
""", """
  yygggy
yy5 5y6 yy
  wwwwww
"""), (r"""
  _.--._
-(: :¤O `>
  `-..-'
""", """
  yygggy
yy5 5y6 yy
  wwwwww
"""))
PUFFED = Sprite(r"""
  \ ' | ' /
 . .-----. .
- /: : : ¤\ -
>(: : : O¤ >=
- \ : : ¤¤/ -
 ' `-----' '
  / , | , \
""", """
  y y y y y
 y yyyyyyy y
y y5 5 5 yy y
yy5 5 5 6yyyy
y w 5 5 wwy y
 w wwwwwww w
  w w w w w
""")

SHRIMP = frames((r"""
 _.-=~°-~
'`///|`
""", """
 rRRRRerr
rrrrrrr
"""), (r"""
 _.-=~°~-
`'|\\/`
""", """
 rRRRRerr
rrrrrrr
"""), filled=False)
SNAIL = Sprite("_(@)_\"", "nnannn", filled=False)
SNAIL_IN = Sprite(" (@) ", " nan ", filled=False)

SKELETON = frames((r"""
\  \ \ \ .--.
 >--+-+-(  x \
/  / / / `--v'
""", """
w  w w w wwww
 wwwwwwww  R w
w  w w w wwww
"""), (r"""
|  \ \ \ .--.
 }--+-+-(  x \
|  / / / `--v'
""", """
w  w w w wwww
 wwwwwwww  R w
w  w w w wwww
"""), filled=False)

GLITCH = frames((r"""
  _.#--%_
|\/0x¤DEAD`@
|/\_BEEF%_,'
   `#--'
""", """
  GGGRRGG
GGGGG GGGGGR
GGGGGGGGRGGG
   GGGGG
"""), (r"""
  _.--#._
|\/0x?D%AD`O
/|\_B#EF__,'
   `-%-'
""", """
  GGRRGGG
CCGGG GRGGGG
CCGGGRGGGGGG
   GGRGG
"""))

SHARK = Sprite(r"""
     _
   ,' |
 ,'   |
/     |
""", """
     s
   ss s
 ss   s
s     s
""", keys={"s": ((176.0, 196.0, 210.0), .42, False)}, solid=True)
SHARKLET = frames((r"""
    /|
 ><({°>
""", """
    dd
 aaaaea
"""), (r"""
    /|
 -<({°>
""", """
    dd
 aaaaea
"""), filled=False)

# ---------------------------------------------------------------- visitors
TUX = frames((r"""
     .--.
 =(#|o_o |
    |:_/ |
~~ //   \ \
~~(|     | )
 ~/'\_ _/`\
  \__)=(__/
""", """
     kkkk
 yyRkeyekk
    kyyykk
yy kk    kk
yykk     kkk
 yyyywwwyyy
  yyyyyyyyy
"""), (r"""
     .--.
 =(#|o_o |
    |:_/ |
-~ //   \ \
~-(|     | )
 -/'\_ _/`\
  \__)=(__/
""", """
     kkkk
 yyRkeyekk
    kyyykk
yy kk    kk
yykk     kkk
 yyyywwwyyy
  yyyyyyyyy
"""))
SUB = frames((r"""
                   __
                  |  `
          ________|__|____
  _   _.-'¤ ___   ___   ___`-.
=( )=(¤¤¤¤¤(___) (___) (___)¤¤`.
=(_)=(¤¤¤¤¤ A S T R A - 1 ¤¤¤¤¤ )
      `-.____________________.-'
""", """
                   aa
                  a  Y
          aaaaaaaaaaaaaaaa
  o   aaaaa YYY   YYY   YYYaaa
oo oooaaaaaYYYYY YYYYY YYYYYaaaa
ooooooaaaaa e e e e e e e aaaaa a
      aaaaaaaaaaaaaaaaaaaaaaaaaa
"""), (r"""
                   __
                  |  `
          ________|__|____
  _   _.-'¤ ___   ___   ___`-.
-( )-(¤¤¤¤¤(___) (___) (___)¤¤`.
-(_)-(¤¤¤¤¤ A S T R A - 1 ¤¤¤¤¤ )
      `-.____________________.-'
""", """
                   aa
                  a  Y
          aaaaaaaaaaaaaaaa
  o   aaaaa YYY   YYY   YYYaaa
oo oooaaaaaYYYYY YYYYY YYYYYaaaa
ooooooaaaaa e e e e e e e aaaaa a
      aaaaaaaaaaaaaaaaaaaaaaaaaa
"""), solid=True)
DUCK = Sprite(r"""
      __
 ___ ( o)>
 \ <_.¤ )
  `----'
""", """
      YY
 YYY YYeoo
 YYYYYYYY
  YYYYYY
""")
BOTTLE = Sprite(r"""
  _
 [_]
 / \
|~~~|
|:::|
|___|
""", """
  n
 nnn
 c c
cyyyc
cyyyc
ccccc
""")
UFO = Sprite(r"""
       ___
   ___/o¤o\___
 .'___________`.
(_o___o___o___o_)
   `-._____.-'
""", """
       ccc
   sssCGCGCsss
 sssssssssssssss
ssYsssRsssGsssYss
   sssssssssss
""", solid=True)
OCTO = frames((r"""
   .-""-.
  /¤o¤¤o¤\
  \¤¤--¤¤/
 _/)/)(\(\_
(_/(_/\_)\_)
""", """
   mmmmmm
  mmemmemm
  mmmmmmmm
 mmmmmmmmmm
mmmmmmmmmmmm
"""), (r"""
   .-""-.
  /¤o¤¤o¤\
  \¤¤--¤¤/
  /(/()\)\
 /_)(_)(_)\_
""", """
   mmmmmm
  mmemmemm
  mmmmmmmm
  mmmmmmmm
 mmmmmmmmmmm
"""))
JELLY = frames((r"""
  .-'"`-.
 /¤.¤¤.¤¤\
 `~~~~~~~'
  ) ( ) (
 (  )  ( )
  )  (  )
""", """
  PPPPPPP
 PPMPPMPPP
 MMMMMMMMM
  p p p p
 p  p  p p
  p  p  p
"""), (r"""
   .-"-.
  /¤.¤.¤\
  `~~~~~'
  ( ) ( )
   )  ( (
  (  )   )
""", """
   PPPPP
  PPMPMPP
  MMMMMMM
  p p p p
   p  p p
  p  p   p
"""), filled=False)
SEAHORSE = Sprite(r"""
  __
 /o`-=
 \_ (
  )(~
 ( _)
  \ \
 (_)/
""", """
  yy
 yeyoo
 yy y
  yyo
 y yy
  y y
 yyyy
""")
NESSIE = Sprite(r"""
                          .-.
                         / °_`>
    __       ___        |  |
 .-'  `-.  .'   `.      |  |
/        \/       \____/   |
""", """
                          ggg
                         g Yggg
    gg       ggg        g  g
 ggg  ggg  ggg   ggg    g  g
g        gg       ggggggg  g
""", filled=False)
KNIGHT = frames(("""
 .^.
 [']|
/|#|+
 / \\ 
""", """
 RRR
 sYsw
asssY
 s s
"""), ("""
 .^. /
 [']/
/|#|
 / \\ 
""", """
 RRR w
 sYsw
asss
 s s
"""), filled=False)
DRAGON = frames((r"""
      /|_
 /\__/ `°\__
(_    ,_____>
  `(_)-(_)
""", """
      ggggg
 ggggg ggRgg
gg    gggggrr
  gggggggg
"""), (r"""
       |\_
 /\__/ `°\__
(_    ,____=>
  (_)`-(_)
""", """
      ggggg
 ggggg ggRgg
gg    gggggrr
  gggggggg
"""))
BOOT = Sprite("""
 ___
|  _|
|  |__
|_____)
""", """
 nnn
n  nn
n  nnn
NNNNNNN
""", solid=True)
HAND = Sprite(r"""
   |      |
   |      |
  /        \
 |  |  |  | \
 |  |  |  |\ |
  \_|__|_/  `'
""", """
   a      a
   a      a
  a        a
 a  a  a  a a
 a  a  a  aa a
  aaaaaaa  aa
""")
MIRRORBALL = frames((r"""
  .-----.
 /_|_|_|_\
|_|_|_|_|_|
|_|_|_|_|_|
 \_|_|_|_/
  `-----'
""", """
  sssssss
 CsYsCsMsC
sMsCsYsCsMs
YsCsMsCsYsC
 sYsCsMsYs
  sssssss
"""), (r"""
  .-----.
 /|_|_|_|\
|_|_|_|_|_|
|_|_|_|_|_|
 \|_|_|_|/
  `-----'
""", """
  sssssss
 MsCsYsCsM
sCsMsCsYsCs
MsYsCsMsCsY
 sCsYsCsMs
  sssssss
"""))
OCTAHEDRON = frames((r"""
    /\
   /||\
  / || \
 /__||__\
 \  ||  /
  \ || /
   \||/
    \/
""", """
    CC
   CCBC
  C CB B
 CCCCBBBB
 M  MP  P
  M MP P
   MMPP
    MP
"""), (r"""
    /\
   /|¤\
  /¤|¤ \
 /__|___\
 \  |¤  /
  \¤| ¤/
   \|¤/
    \/
""", """
    CC
   CCBC
  CCCB B
 CCCCBBBB
 M  MP  P
  MMMP P
   MMPP
    MP
"""), (r"""
    /\
   /¤|\
  / ¤|¤\
 /___|__\
 \  ¤|  /
  \¤ |¤/
   \¤|/
    \/
""", """
    CC
   CCBC
  C CB B
 CCCCBBBB
 M  MP  P
  M MP P
   MMPP
    MP
"""))

# ---------------------------------------------------------------- things on the sand
ARCH = Sprite(r"""
          /\
         /  \
        /\   \
       /      \
      /   __   \
     /  .'¤¤`.  \
    /  /¤¤¤¤¤¤\ -\
   /  |¤¤¤¤¤¤¤¤|  \
  /__-|¤¤¤¤¤¤¤¤|-__\
""", """
          bb
         b  b
        bb   b
       b      b
      b   bb   b
     b  bxxxxb  b
    b  bxxxxxxb bb
   b  bxxxxxxxxb  b
  bbbbbxxxxxxxxbbbbb
""", solid=True)
CHEST = Sprite(r"""
   ____________
  /___________/|
 |  __¤[]¤__  ||
 |___________ |/
""", """
   nnnnnnnnnnnn
  nnnnnnnnnnnnnN
 n  nnnYYnnn  nN
 nnnnnnnnnnnn nN
""", solid=True)
CHEST_OPEN = Sprite(r"""
   ____________
  /           /|
 /___________/ |
 |.:*°$*:.°*:|||
 |  __¤[]¤__  ||
 |___________ |/
""", """
   nnnnnnnnnnnn
  n           nN
 nnnnnnnnnnnnn N
 nYYYYYYYYYYYnNN
 n  nnnYYnnn  nN
 nnnnnnnnnnnn nN
""", solid=True)
MACHINE = Sprite(r"""
  .-------------------.
 /  .---------------.  \
|  |¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤|  |
|  |¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤|  |  _________
|  |¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤|  | |  _____  |
|  |¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤¤|  | | |=====| |
 \  `---------------'  /  | [_____] |
  `-----.-------.-----'   |  486 ¤o |
 ______/_________\______  |  :::::  |
/_:_:_:_:_:_:_:_:_:_:_:_\ |_________|
""", """
  aaaaaaaaaaaaaaaaaaaaa
 a  kkkkkkkkkkkkkkkkk  a
a  kxxxxxxxxxxxxxxxxxk  a
a  kxxxxxxxxxxxxxxxxxk  a  aaaaaaaaa
a  kxxxxxxxxxxxxxxxxxk  a a  kkkkk  a
a  kxxxxxxxxxxxxxxxxxk  a a kkkkkkk a
 a  kkkkkkkkkkkkkkkkk  a  a kkkkkkk a
  aaaaaaaaaaaaaaaaaaaaa   a  YYYaG a
 aaaaaaaaaaaaaaaaaaaaaaa  a  kkkkk  a
akakakakakakakakakakakaka aaaaaaaaaaa
""", keys={"a": (P.rgb("b9a98a"), .26, False), "k": (P.rgb("8a7c64"), .26, False)}, solid=True)
SIGN = Sprite(r"""
.-------------.
| NO PHISHING |
|  - mgmt. -  |
`------.------'
       |
       |
""", """
nnnnnnnnnnnnnnn
n yy yyyyyyyy n
n  n nnnnn n  n
nnnnnnnnnnnnnnn
       N
       N
""", solid=True)
ROCKS = [Sprite(r"""
     __
  .-'  `-._
 /  .  '   `.
/_____'______\
""", """
     dd
  ddd  ddkk
 d  k  k   kk
dddddddkkkkkkk
"""), Sprite(r"""
   _.-._
 .' .   `-.
/__________\
""", """
   ddddd
 dd k   kkk
ddddddkkkkkk
"""), Sprite(r"""
  .--.
 /  ' \
""", """
  dddd
 d  k k
""")]
WOOD = Sprite(r"""
                 \\                    __
     __           \\        _    ___.-'
      `-.__        \\   ___//__.'
           `-.___ __\\-'     _/
                 `     ¤ .  '  `-.___
          _____.  '   .     ___      `-._
     _.--'    '  .  ' ___.-'   `-._  '   `-.__
  .-'  .  '  ___.---'             `-.__.  '  .`-._
""", """
                 nn                    nn
     nn           nn        n    nnnnnn
      nnnnn        nn   nnnnnnnn
           nnnnnn nnnnnn     nn
                 n     n N  n  nnnnnn
          NNNNNN  N   N     nnn      nnnn
     NNNNN    N  N  N NNNNNN   nnnn  N   nnnnn
  NNN  N  N  NNNNNNN             nnnnnnN  N  Nnnnn
""")

# ---------------------------------------------------------------- Pixel, vintage-modded robotic cat
_CATK = {"q": (P.rgb("9fb4b0"), .2, False), "u": (P.rgb("5f7672"), .24, False)}
PIXEL_SIT = frames((r"""
    |\     /|
    | \___/ |
   [|  _¤_  |]
    | (o¤o) |
    |= `^' =|
     \_____/
    .'|###|`.
   /  |___|  \    _
  |  /:::::\  |  / )
  | |  | |  | | / /
  (_|__|_|__|_)/_/
""", """
    qq     qq
    q qqqqq q
   YqqqqqqqqqY
    q GGqGG q
    uu qaq uu
     qqqqqqq
    qqGGGGGqq
   q  uuuuu  q    u
  q  quuuuuq  q  u u
  q q  q q  q q u u
  qqqqqqqqqqqqquuu
"""), (r"""
    |\     /|
    | \___/ |
   [|  _¤_  |]
    | (o¤o) |
    |= `^' =|
     \_____/
    .'|###|`.
   /  |___|  \
  |  /:::::\  |  __
  | |  | |  | |_/  )
  (_|__|_|__|_)___/
""", """
    qq     qq
    q qqqqq q
   YqqqqqqqqqY
    q GGqGG q
    uu qaq uu
     qqqqqqq
    qqGGGGGqq
   q  uuuuu  q
  q  quuuuuq  q  uu
  q q  q q  q quu  u
  qqqqqqqqqqqqquuuuu
"""), keys=_CATK)
PIXEL_BLINK = Sprite(r"""
    |\     /|
    | \___/ |
   [|  _¤_  |]
    | (-¤-) |
    |= `^' =|
     \_____/
    .'|##.|`.
   /  |___|  \    _
  |  /:::::\  |  / )
  | |  | |  | | / /
  (_|__|_|__|_)/_/
""", """
    qq     qq
    q qqqqq q
   YqqqqqqqqqY
    q GGqGG q
    uu qaq uu
     qqqqqqq
    qqGGGuuqq
   q  uuuuu  q    u
  q  quuuuuq  q  u u
  q q  q q  q q u u
  qqqqqqqqqqqqquuu
""", keys=_CATK)
PIXEL_NAP = frames((r"""
        |\___/|
   ____[| -¤- |]__
 .'  :  : `^' /   `.
(  :   : \___/ :    )
 ~=~=~=~=~=~=~=~=~=~
""", """
        qqqqqqq
   qqqqYq GqG qYqq
 qq  u  u qaq q   qq
q  u   u qqqqq u    q
 rrwwrrwwrrwwrrwwrrw
"""), (r"""
        |\___/|
   ____[| -¤- |]__
 .'  :  : `^' /   `.
(    :   \___/  :   )
 ~=~=~=~=~=~=~=~=~=~
""", """
        qqqqqqq
   qqqqYq uqu qYqq
 qq  u  u qaq q   qq
q    u   qqqqq  u   q
 rrwwrrwwrrwwrrwwrrw
"""), keys=_CATK)
PIXEL_WALK = frames((r"""
  _                |\__/|
 ( \    __________[| oo |]
  \ `--'  :###:  :| `^'=|
   \  :    ---   :  .--'
    | |__________| |
    | |  \ \    / /| |
    (_|  (_|   (_/ (_|
""", """
  u                qqqqqq
 u u    qqqqqqqqqqYq GG qY
  u uuuqqqGGGGG  qq qaquuq
   u  u   uuu   u  qqqq
    q qqqqqqqqqqqq q
    q q  q q    q qq q
    qqq  qqq   qqq qqq
"""), (r"""
   _               |\__/|
  | |   __________[| oo |]
  | `--'  :###:  :| `^'=|
   \  :    ---   :  .--'
    \ \__________/ /
     \ \| |    | |\ \
     (_|(_|    (_| (_|
""", """
   u               qqqqqq
  u u   qqqqqqqqqqYq GG qY
  u uuuqqqGGGGG  qq qaquuq
   u  u   uuu   u  qqqq
    q qqqqqqqqqqqq q
     q qq q    q qq q
     qqqqqq    qqq qqq
"""), keys=_CATK)
PAW = Sprite(r"""
|¤:¤¤:¤|
|¤¤:¤:¤|
|¤:¤¤¤¤|
/_¤_¤_¤\
(_)(_)(_)
""", """
qqqqqqqq
qqqqqqqq
qqqqqqqq
qqqqqqqq
mmmmmmmmm
""", keys=_CATK, solid=True)
