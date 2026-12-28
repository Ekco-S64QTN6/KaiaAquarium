# KAIA // AQUARIUM

Kaia's planted tank, in ASCII, in a terminal. It is also a screensaver.

Kaia (the persona of [Kaiacord](https://github.com/Ekco-S64QTN6/Kaiacord)) talks about her aquarium: twenty gallons, fine
sand, anubias, Java fern, bacopa, a light on a 24-hour ramp, and no fish, because she can't
decide between neon tetras and kuhli loaches. Here she gets both, and most of the shortlist.

![The tank by day](docs/day.png)

![By moonlight](docs/night.png)

It draws a grid of characters with 24-bit colour and sends only what changed. Over two
monitors it is one tank, 384 by 54 characters: fish swim from one screen to the other.

![Over both monitors](docs/both.png)

## Run it

```bash
./kaia-aquarium.py              # in this terminal; ? shows the keys
./kaia-aquarium.py --empty      # as it is at home: no fish
./kaia-aquarium.py --play       # over the whole desktop, as the screensaver
./kaia-aquarium.py --tour       # short, labelled visits, one at a time
./kaia-aquarium.py --visitors   # the field guide, with names you can use below
./kaia-aquarium.py --betta veil --visit glass
./kaia-aquarium.py --log        # what has turned up so far, with hints for the rest
./kaia-aquarium.py --help       # the rest
```

It needs Python 3.12 or newer, numpy and a terminal with 24-bit colour. `--play` opens kitty;
`--still` and `--clip` need Pillow and ffmpeg. The drawings were made for Maple Mono NF, and any
monospaced font will do. 80 by 24 is enough for a small tank. The tank is the whole screen;
`--room` draws the room around it too (her window, the desk, Pixel, and what she says), from
about 150 columns.

| Key | |
|:--|:--|
| space | feed them |
| `l` | on to the next light: moonlight, sunrise, daylight, sunset |
| `t` | tap the glass |
| `b` | bubbles |
| `e` | something from the list |
| `v` | invite the next visitor |
| `V` | open the field guide |
| `i` | identify the visitor, or the resident betta between visits |
| `:visit crown` | ask for a copper crowntail |
| `0` | with or without fish |
| `g` | the logbook. Left and right page through either list |
| `:` | type something |
| `q` | leave |

The mouse works too: the water, the top edge, the computer, the chest, the snails. With
`--room`, `p` sends Pixel out on his rounds and `n` hides the words.

## Visitors

One visitor at a time swims in from beyond the glass and out the other side.
Watch the knifefish back up, the hatchetfish skim the surface and the bettas stop
to look at you. The first visitor sets off within six seconds in an undisturbed tank.
Once its tail clears the far edge, there's a pause of 6 to 15 seconds. Asking for
another fish lets the current one finish crossing first.

The tank shuffles [ten betta looks](docs/bettas.png) among [twelve other species](docs/visitors.png).
A large tank picks one resident betta and leaves its look out of the rotation.
`--betta` sets that choice. Visitors need at least 48 columns per pane and 14 rows
of water. A resident betta needs 100 columns and 26 rows. `--empty` keeps both away.

The number of residents depends on the water available. At 192 by 54 there are
24 neons, 7 embers, 5 fry, 5 larger fish and a loach. Across two screens that size
the tank shares 36 neons, 10 embers, 5 fry, 8 larger fish and one loach.
The schools look for open water on either side of the seam. Use `--panes 2` to
set the number of screens yourself.

`--tour` shows all 22 designs with their names, speeds up crossings, and pauses
automatic surprises. You can still request one with `e` or type its name after `:`.
Use `--visit` to pick the first visitor in either mode. For a close look at the artwork,
run `python3 tools/field_guide.py` to render both illustrated guides with the local font.

## What happens in it

A day in the tank takes 20 minutes and starts at the hour it is (`--clock` keeps real time).
Watch a betta pause at the glass. It fans both steering fins to hold still, then
turns head first, with the tail sweeping around behind it. The moving shafts of
light catch its scales as it glides away. Even the little tetras turn briefly
face-on, and the banded kuhli sometimes leaves the sand for a dance up the glass.

The snails clean, the plants pearl by day, and the 486 on the sand runs whatever it feels like.
The pump works as hard as this computer does,
and when music is playing the air stones dance to it (through `cava`, if it is installed).

There are 63 surprises. One turns up every half minute or so, the ones that haven't been seen
yet more often, and a few keep an appointment or a date. What has been seen is written in the
logbook, `~/.local/state/kaia-aquarium/logbook.json`. `--spoilers` lists them all.
When the neons spell something, bubbles fill in the dots they can't cover.

## As the screensaver

`kaia-desktop` in [arch-config](https://github.com/Ekco-S64QTN6/arch-config) starts it when the desktop has been idle for ten minutes
(`KAIA_SAVER` in `kaia-maze.service` chooses between it and KAIA // MAZE). There, any key, click or movement of the mouse ends it.

The tank draws on the CPU at 20 frames per second by default. Use `--fps 15` to give it less work.

## How it is put together

| File | |
|:--|:--|
| `aquarium/app.py` | the program: options, keys, the loop, the screensaver's window |
| `aquarium/world.py` | everything in the tank, moved along and drawn in order |
| `aquarium/tank.py` | the light, the layout for any size, the plants, the city, the sand |
| `aquarium/life.py` | shoals, fish, loaches, shrimp, snails, bubbles |
| `aquarium/room.py` | what is around the tank: the neon, the desk, Pixel, the 486's screen |
| `aquarium/fishes.py` | the bigger fish, with strokes for each fin ray, scale pattern and outline. Thin whiskers and trailing fins use the font samples in `glyphs.py` |
| `aquarium/species.py` | the visitor catalogue, fin shapes, colours and swimming preferences |
| `aquarium/visitors.py` | the rotation, invitations and movement across the tank |
| `aquarium/sprites.py` | the typed drawings |
| `aquarium/eggs.py` | the surprises, the director that picks them, the logbook |
| `aquarium/voice.py` | what she says |
| `aquarium/music.py` | what is playing, from cava |
| `aquarium/screen.py` | the picture as cells, and the escape codes for what changed |
| `aquarium/shot.py` | a frame as a picture, without a terminal |

A surprise is a generator in `eggs.py` with `@egg(id, title, hint, …)` above it: it starts what
it needs, `yield`s once a frame, and puts everything back at the end. The tests run every one of
them at three sizes and fail if one never ends or leaves something behind.

```bash
python3 -m unittest             # a minute or two
```

## The trailer

`tools/trailer.py` films a 60-second 4K trailer. The camera follows an orchid halfmoon, the ten bettas
come to life in the field guide, and the tank gets a little strange after dark. The music uses the
instruments from KAIA's login intro (`~/github/arch-config/kaia-desktop/intro` or `KAIA_INTRO`).
The bubbles, disco lights and Strudel sequencer move to the beat. Rendering needs numpy, scipy,
Pillow and ffmpeg.

```bash
python3 tools/trailer.py --sheet sheet.png all   # one frame of every shot, to look at first
python3 tools/trailer.py --out trailer.mp4       # 3840x2160, 60 fps; several minutes
```
