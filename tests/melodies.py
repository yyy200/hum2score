"""Test melodies as (note name, beats) lists, and a sine-tone synthesizer for them."""
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))  # find the modules under test

SR = 22050
BPM = 100
GAP = 0.12  # silence at the end of each note, so repeated notes are separate

MELODIES = {
    "c_major_scale": [(n, 1) for n in "C4 D4 E4 F4 G4 A4 B4 C5 B4 A4 G4 F4 E4 D4 C4".split()],
    "twinkle": [(n, 1) for n in "C4 C4 G4 G4 A4 A4".split()] + [("G4", 2)],
    "ode_to_joy": [(n, 1) for n in "E4 E4 F4 G4 G4 F4 E4 D4".split()],
    # 3/4: two beats of rest, so the G G pickup lands on beat 3
    "happy_birthday": [(None, 2), ("G4", 0.5), ("G4", 0.5), ("A4", 1), ("G4", 1), ("C5", 1),
                       ("B4", 2)],
    "octave_leap": [("C4", 2), ("C5", 2), ("C4", 2)],
}


def names(melody):
    return [n for n, _ in melody if n]


def synth(path, melody, bpm=BPM):
    """Write `melody` to `path` as sine tones; a note name of None is a rest."""
    parts = []
    for name, beats in melody:
        dur = beats * 60 / bpm
        t = np.arange(round(dur * SR)) / SR
        if name is None:
            parts.append(np.zeros(len(t)))
            continue
        fade = np.clip(np.minimum(t / 0.01, (dur - GAP - t) / 0.02), 0, 1)
        parts.append(0.5 * fade * np.sin(2 * np.pi * librosa.note_to_hz(name) * t))
    sf.write(path, np.concatenate(parts), SR)
    return path


def heard(wav, engine, bpm=BPM):
    """Note names found by transcribe -> cleanup."""
    from cleanup import cleanup
    from transcribe import transcribe
    return [librosa.midi_to_note(m, unicode=False)
            for _, _, m in cleanup(transcribe(wav, engine), bpm)]
