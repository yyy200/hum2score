"""Play a rendered score through the speakers."""
from pathlib import Path

import numpy as np
import pretty_midi
import sounddevice as sd

SR = 44100


def _tone(phase):
    return np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)


def synthesize(score):
    """Audio for a score, given any of its files: the .mid next to it is what gets played."""
    midi = Path(score).with_suffix(".mid")
    if not midi.exists():
        raise FileNotFoundError(f"No MIDI file at {midi}")
    return 0.5 * pretty_midi.PrettyMIDI(str(midi)).synthesize(fs=SR, wave=_tone)


def play(score):
    sd.play(synthesize(score).astype("float32"), SR)
    try:
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()
