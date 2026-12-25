"""hum2score: hum or play a melody, get sheet music."""
import argparse
import json
import subprocess
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import librosa

from cleanup import cleanup
from play import play
from score import parse_key, render
from transcribe import transcribe


def parse_args():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--bpm", type=float, required=True, help="quarter notes per minute")
    common.add_argument("--engine", choices=["pyin", "basic-pitch"], default="pyin")
    common.add_argument("--anchor-first", action="store_true", help="put the first note on beat 1")
    common.add_argument("--grid", type=int, default=4, help="grid steps per quarter note")
    common.add_argument("--ts", default="4/4", help="time signature")
    common.add_argument("--key", help="G, Bb, F#m ... (default: detect)")
    common.add_argument("--min-len", type=float, default=0.08, help="drop shorter notes (s)")
    common.add_argument("--merge-gap", type=float, default=0,
                        help="join same-pitch notes closer than this (s)")
    common.add_argument("--play", action="store_true", help="play the score when it is done")

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", parents=[common], help="record from the mic")
    rec.add_argument("--bars", type=int, default=4)
    rec.add_argument("--tune", help="what you will hum, to test on it later (see tests/tunes.json)")
    file = sub.add_parser("file", parents=[common], help="use an existing WAV")
    file.add_argument("wav")
    player = sub.add_parser("play", help="play a score made earlier")
    player.add_argument("score", help="its .mid, .svg or .musicxml, e.g. out/twinkle.svg")

    args = ap.parse_args()
    if args.cmd == "play":
        return args
    if args.cmd == "record" and args.tune:
        tunes = json.loads((Path(__file__).parent / "tests/tunes.json").read_text())
        if args.tune not in tunes:
            ap.error(f"unknown tune {args.tune}. Add it to tests/tunes.json or use: {', '.join(tunes)}")
    if args.key:
        try:
            parse_key(args.key)  # fail before recording, not after
        except ValueError as e:
            ap.error(str(e))
    args.beats = Fraction(args.ts) * 4 if args.cmd == "record" else None
    if args.beats and args.beats.denominator != 1:
        ap.error(f"record needs a whole number of quarter notes per bar, not {args.ts}")
    return args


def main():
    args = parse_args()
    if args.cmd == "play":
        try:
            return play(args.score)
        except FileNotFoundError as e:
            raise SystemExit(str(e))
    if args.cmd == "record":
        from record import record
        beats = int(args.beats)
        wav = f"hums/take-{datetime.now():%Y%m%d-%H%M%S}.wav"
        print(f"{beats} clicks count-in, then {args.bars} bars. Use headphones.")
        record(wav, args.bpm, args.bars, count_in=beats, beats_per_bar=beats)
        settings = {"bpm": args.bpm, "grid": args.grid, "tune": args.tune}
        Path(wav).with_suffix(".json").write_text(json.dumps(settings))
        print(f"take:     {wav}")
    else:
        wav = args.wav

    q = cleanup(transcribe(wav, args.engine), args.bpm, args.grid, args.min_len,
                merge_gap=args.merge_gap, anchor_first=args.anchor_first)
    if not q:
        raise SystemExit("No notes found. Try a louder take or a smaller --min-len.")
    svg, xml, mid = render(q, args.bpm, args.ts, args.key, f"out/{Path(wav).stem}", args.grid)
    print("notes:   ", " ".join(librosa.midi_to_note(m, unicode=False) for _, _, m in q))
    print(f"svg:      {svg}\nmusicxml: {xml}\nmidi:     {mid}")
    subprocess.run(["open", svg])
    if args.play:
        play(mid)


if __name__ == "__main__":
    main()
