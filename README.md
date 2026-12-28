# hum2score

Hum a tune at your laptop, get sheet music back.

<img src="docs/twinkle.svg" alt="The first two bars of Twinkle Twinkle Little Star, as engraved by hum2score" width="700">

That score came out of a WAV file, with no notes typed in. The WAV was made of clean computer tones, which is the easy case. A person humming into a laptop is the hard case: they slide into notes, wobble on them, drift off pitch, and run repeated notes together. Most of the code here is about that.

You get three files per tune: an SVG to look at, MusicXML to open in a notation editor, and MIDI to play.

## Quick start

You need a Mac and [uv](https://docs.astral.sh/uv/), which fetches the right Python (3.13 or newer) and everything else.

```bash
uv sync
```

Hum four bars at 90 beats per minute. You hear one bar of clicks first, then you sing along with them:

```bash
uv run cli.py record --bpm 90
```

The recording is saved in `hums/`, the score goes to `out/`, and the SVG opens by itself. macOS asks for microphone permission the first time.

Already have a recording of a single melody?

```bash
uv run cli.py file my-tune.wav --bpm 100
```

Hear a score you made earlier:

```bash
uv run cli.py play out/my-tune.svg
```

No voice handy? This makes the example above from scratch:

```bash
uv run python -c "import sys; sys.path.insert(0, 'tests'); from melodies import *; synth('twinkle.wav', MELODIES['twinkle'])"
uv run cli.py file twinkle.wav --bpm 100 --key C
```

(Leave out `--key C` and it guesses F major. In its defence, those seven notes never touch the B that would settle it.)

## Watch it write while you sing

```bash
uv run live.py
```

This opens a page at `http://localhost:8765` where notes appear on the staff as you sing. When you stop, it saves the take and lets you play back the score or your own voice, with the current note lit up. The server listens only on your own computer.

The page re-cuts the whole tune every time new sound arrives, so an early note can still be corrected by what you sing later. It waits for eight notes before it commits to a key signature, because one that keeps changing its mind is distracting.

## How it works

**1. Record** (`record.py`). Without headphones, the click track leaks into the microphone. That turns out to be useful. The click is at 4 kHz, well above the notes anyone hums, so the program can find it in the recording, measure exactly how late the sound arrived, and put beat 1 in the right place. Then it filters the click out. If it can't hear the click, because you did wear headphones, it falls back to the delay the audio system reports.

**2. Find the notes** (`transcribe.py`). [pYIN](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html) gives a pitch for every 12 ms of sound. Turning that wavy line into notes takes a few steps:

- Cut where the voice briefly dips in loudness or clarity. That is often the only sign of a repeated note.
- Split what is left into flat stretches. Every extra split has a cost, so vibrato stays one note and a real step becomes two. Short scoops into a note are absorbed by it.
- Round to semitones, but not one note at a time. It tries 20 tunings in every key and keeps the combination that fits the whole tune, because people who hum a bit flat tend to stay a bit flat.

**3. Clean up** (`cleanup.py`). Drop blips, keep one voice, fix stray octave jumps, and snap everything to a rhythmic grid.

**4. Engrave** (`score.py`). [music21](https://www.music21.org/) builds the score, picks a key if you didn't, and uses the bass clef for low voices. [Verovio](https://www.verovio.org/) draws it.

## How accurate is it?

On clean computer tones, 100%. That number is nearly worthless: early versions passed those tests and then fell apart on a real voice.

So here is the same code on real people. Each take is a known tune, and the score is the share of notes that came out right and in order, in whatever key it was sung. Extra notes count against it.

| What was recorded | Takes | Average | Worst to best |
|---|---|---|---|
| Hummed into a MacBook | 5 | 85% | 73 to 100% |
| Hummed into phones | 28 | 80% | 38 to 100% |
| Sung "da da da" into phones | 28 | 71% | 40 to 100% |

Some caveats:

- This is a small test: a handful of singers and familiar tunes, and the program was tuned on many of these same takes. Expect less from a new voice.
- Two of the MacBook takes predate the current recorder, and their timing and click noise were corrected afterwards.
- Another 11 hummed takes are left out because the singing strayed too far from the tune to serve as an answer key. They average 38%.
- It measures which notes were heard, not whether their rhythm was right.

There is a second engine, Spotify's [basic-pitch](https://github.com/spotify/basic-pitch), behind `--engine basic-pitch`. On the same hums it averages 57% on the MacBook takes and 62% on the phone takes, so the default stays pYIN. It may do better on instruments.

The recordings are people's voices, so they are kept out of git. The tests that need them skip themselves when they aren't there.

## Knobs

These work with both `record` and `file`:

| Option | Default | What it does |
|---|---|---|
| `--bpm` | required | Speed, in quarter notes per minute. It is not detected for you. |
| `--ts` | `4/4` | Time signature |
| `--key` | detected | `G`, `Bb`, `F#m` and so on |
| `--grid` | `4` | Steps per quarter note. `4` allows sixteenths, `2` stops at eighths. Lower it if the rhythm looks fussy. |
| `--min-len` | `0.08` | Drop notes shorter than this, in seconds |
| `--merge-gap` | `0` | Join notes of the same pitch closer than this, in seconds. Helps if one note comes out as several, but real repeats can merge too. |
| `--anchor-first` | off | Put the first note on beat 1. Useful for a WAV that starts with silence. |
| `--engine` | `pyin` | Or `basic-pitch`, which downloads its own older Python on first use |
| `--play` | off | Play the score when it is done |

`record` also takes `--bars` (default 4) and `--tune`, which labels a take with a tune from `tests/tunes.json` so you can measure accuracy on it later.

The finer settings, such as how much wobble fits in one note, are named constants with comments at the top of `transcribe.py`.

## Collecting hums from other people

Your own voice is a poor test set. Two tools gather more:

- `uv run collect.py` serves a page to phones on your Wi-Fi: pick a tune, listen, sing it, send it. Phones only allow the microphone over HTTPS, so it makes its own certificate, and each phone warns about that once.
- `uv run web.py --help` covers an invite-only version for Cloudflare. To run your own, replace the storage ids in `web/wrangler.jsonc`.

Both ask for consent before anything is sent, and the sender can delete a take right after sending it.

## Tests

```bash
uv run --with pytest pytest tests
```

Some tests use a synthetic bad singer: low, out of tune, with vibrato, a scoop into every note, and the click leaking into the mic. The online page is tested against a local copy of Cloudflare's tools, which needs Node.

To compare both engines on the clean melodies:

```bash
uv run tests/report.py
```

## Limits

- One note at a time. No chords, no harmony.
- You set the tempo, and you have to keep to it.
- Repeated notes hummed smoothly, with no gap, tend to merge into one. This is the biggest source of mistakes.
- Notes sung before beat 1 are cut off by `record`.
- It listens between about 65 and 1000 Hz, roughly C2 to B5.
- `record` and the live page need a whole number of quarter notes per bar, so 6/8 works and 7/8 doesn't.
- Built and tested only on a Mac. It opens the score with the macOS `open` command, for one.

## Licence

[MIT](LICENSE). That covers the code. The recordings are not included.
