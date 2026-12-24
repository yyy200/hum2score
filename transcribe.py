"""Turn a WAV into a list of notes."""
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
from scipy.signal import medfilt

FMIN, FMAX, HOP = 65, 1000, 256


@dataclass
class Note:
    start: float  # seconds
    end: float    # seconds
    pitch: int    # MIDI number
    conf: float   # 0..1


def transcribe(wav, engine="pyin"):
    return {"pyin": _pyin, "basic-pitch": _basic_pitch}[engine](wav)


def _pyin(wav):
    y, sr = librosa.load(wav, sr=22050)
    # A short frame (default is 2048) keeps the small gaps between repeated notes visible.
    f0, voiced, prob = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=sr, hop_length=HOP,
                                    frame_length=1024)
    midi = np.zeros(len(f0))  # 0 = unvoiced
    midi[voiced] = np.round(librosa.hz_to_midi(f0[voiced]))
    midi = medfilt(midi, 5).astype(int)

    edges = np.flatnonzero(np.diff(midi)) + 1
    bounds = [0, *edges, len(midi)]
    return [Note(float(a * HOP / sr), float(b * HOP / sr), int(midi[a]), float(prob[a:b].mean()))
            for a, b in zip(bounds, bounds[1:]) if midi[a] > 0]


def _basic_pitch(wav):
    # basic-pitch needs an older Python, so it runs in its own uvx environment.
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["uvx", "--python", "3.11", "--with", "setuptools<82", "basic-pitch", tmp, str(wav),
               "--save-midi", "--minimum-frequency", str(FMIN), "--maximum-frequency", str(FMAX)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        midis = list(Path(tmp).glob("*.mid"))
        if done.returncode or not midis:
            raise RuntimeError(f"basic-pitch failed:\n{done.stdout}\n{done.stderr}")
        pm = pretty_midi.PrettyMIDI(str(midis[0]))
    notes = [Note(float(n.start), float(n.end), n.pitch, n.velocity / 127)
             for inst in pm.instruments for n in inst.notes]
    return sorted(notes, key=lambda n: n.start)
