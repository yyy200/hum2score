"""Engrave quantized notes as MusicXML, MIDI and SVG."""
import re
from fractions import Fraction
from pathlib import Path
from statistics import median

import verovio
from music21 import clef, key as m21key, metadata, meter, note, pitch, stream, tempo


def parse_key(text):
    """'G', 'Bb', 'F#m' or 'A minor' -> music21 Key."""
    m = re.fullmatch(r"([A-Ga-g])([#b]?)\s*(m|min|minor|maj|major)?", text.strip())
    if not m:
        raise ValueError(f"Unknown key {text!r}, try something like G, Bb, F#m or 'A minor'")
    tonic = m[1].upper() + m[2].replace("b", "-")
    return m21key.Key(tonic, "minor" if m[3] in ("m", "min", "minor") else "major")


def render(q, bpm, ts="4/4", key=None, out="out/score", grid=4):
    """Write out.svg, out.musicxml and out.mid; return their paths in that order."""
    part = stream.Part()
    pos = 0
    for start, end, midi in q:
        if start > pos:
            part.append(note.Rest(quarterLength=Fraction(start - pos, grid)))
        # Go through the name: music21 prints needless naturals on notes made from MIDI numbers.
        name = pitch.Pitch(midi).nameWithOctave
        part.append(note.Note(name, quarterLength=Fraction(end - start, grid)))
        pos = end
    bar = meter.TimeSignature(ts).barDuration.quarterLength
    if missing := -Fraction(pos, grid) % Fraction(bar):
        part.append(note.Rest(quarterLength=missing))  # fill the last bar

    k = parse_key(key) if key else part.analyze("key")
    k = m21key.Key(k.tonic, k.mode)  # a plain key signature, without analysis extras
    # Flat keys spell black notes as flats, sharp keys as sharps.
    for n in part.notes:
        if n.pitch.accidental and n.pitch.accidental.alter * k.sharps < 0:
            n.pitch = n.pitch.getEnharmonic()

    low = median(midi for _, _, midi in q) < 60
    for el in (clef.BassClef() if low else clef.TrebleClef(), k, meter.TimeSignature(ts),
               tempo.MetronomeMark(number=bpm)):
        part.insert(0, el)

    score = stream.Score([part.makeNotation()])
    score.metadata = metadata.Metadata(title=Path(out).name, composer=" ")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    svg, xml, mid = f"{out}.svg", f"{out}.musicxml", f"{out}.mid"
    score.write("musicxml", xml)
    score.write("midi", mid)

    tk = verovio.toolkit()
    # The tall page keeps long takes on page 1; adjustPageHeight then crops it.
    tk.setOptions({"pageWidth": 2100, "pageHeight": 60000, "adjustPageHeight": True})
    if not tk.loadFile(xml):
        raise RuntimeError(f"verovio could not read {xml}")
    Path(svg).write_text(tk.renderToSVG(1))
    return svg, xml, mid
