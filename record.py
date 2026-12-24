"""Record the mic against a click track."""
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 22050
TAIL = 0.5  # extra seconds recorded so latency compensation never runs short


def click_track(bpm, bars, count_in, beats_per_bar):
    beats = count_in + bars * beats_per_bar
    track = np.zeros(int((beats * 60 / bpm + TAIL) * SR), dtype="float32")
    t = np.arange(int(0.03 * SR)) / SR
    blip = np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 120)
    for i in range(beats):
        downbeat = (i - count_in) % beats_per_bar == 0
        start = int(i * 60 / bpm * SR)
        track[start:start + len(blip)] = blip * (0.8 if downbeat else 0.35)
    return track


def record(path, bpm, bars=4, count_in=4, beats_per_bar=4):
    """Record `bars` bars after a count-in and write them to `path` (beat 1 = sample 0)."""
    audio = sd.playrec(click_track(bpm, bars, count_in, beats_per_bar),
                       samplerate=SR, channels=1, dtype="float32")
    # The mic hears each click one output + input latency after it was sent.
    latency = sum(sd.get_stream().latency)
    sd.wait()

    start = int((count_in * 60 / bpm + min(latency, TAIL)) * SR)
    take = audio[start:start + int(bars * beats_per_bar * 60 / bpm * SR), 0]
    if np.abs(take).max() < 1e-4:
        print("Warning: the take is silent. Check the microphone permission for your terminal.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, take, SR)
    return path
