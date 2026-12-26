# KAIA // AQUARIUM

Kaia's planted tank, in ASCII, in a terminal. It is also a screensaver.

Kaia (the persona of [Kaiacord](../Kaiacord)) talks about her aquarium: twenty gallons, fine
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
| `0` | with or without fish |
| `g` | the logbook |
| `:` | type something |
| `q` | leave |

The mouse works too: the water, the top edge, the computer, the chest, the snails. With
`--room`, `p` sends Pixel out on his rounds and `n` hides the words.

## What happens in it

A day in the tank takes 20 minutes and starts at the hour it is (`--clock` keeps real time).
The shoals school, the big ones cruise, a loach digs, the snails clean, the plants pearl by day, and
the 486 on the sand runs whatever it feels like. The pump works as hard as this computer does,
and when music is playing the air stones dance to it (through `cava`, if it is installed).

There are 53 surprises. One turns up every half minute or so, the ones that haven't been seen
yet more often, and a few keep an appointment or a date. What has been seen is written in the
logbook, `~/.local/state/kaia-aquarium/logbook.json`. `--spoilers` lists them all.

## As the screensaver

`~/github/arch-config/kaia-desktop` starts it when the desktop has been idle for ten minutes
(`KAIA_SAVER` in `kaia-maze.service` chooses between it and KAIA // MAZE). There, any key, click or movement of the mouse ends it.

It uses about a fifth of one CPU core over two monitors, and next to nothing of the GPU.

## How it is put together

| File | |
|:--|:--|
| `aquarium/app.py` | the program: options, keys, the loop, the screensaver's window |
| `aquarium/world.py` | everything in the tank, moved along and drawn in order |
| `aquarium/tank.py` | the light, the layout for any size, the plants, the city, the sand |
| `aquarium/life.py` | shoals, fish, loaches, shrimp, snails, bubbles |
| `aquarium/room.py` | what is around the tank: the neon, the desk, Pixel, the 486's screen |
| `aquarium/fishes.py` | the bigger fish, drawn from their shapes: every cell takes the character nearest to what is in it (`glyphs.py`, from `tools/make_glyphs.py`) |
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

`tools/trailer.py` films the 61-second 4K trailer: twenty tanks with fixed seeds, cut on the beat of a
tune played on the instruments of KAIA's login intro (`~/github/arch-config/kaia-desktop/intro`,
or `KAIA_INTRO`), and the bubbles dance to it. It needs numpy, scipy, Pillow and ffmpeg.

```bash
python3 tools/trailer.py --sheet sheet.png all   # one frame of every shot, to look at first
python3 tools/trailer.py --out trailer.mp4       # 3840x2160, 60 fps; several minutes
```
