"""Record the mic against a click track."""
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, correlate, sosfiltfilt

SR = 22050
CLICK_HZ = 4000  # well above a voice, so a click leaking into the mic can be filtered out
MAX_LAG = 0.5    # longest speaker-to-mic delay we look for, in seconds
EXTRA_LATENCY = 0.106  # sounddevice over-reports by this much, measured on a MacBook Pro


def click_track(bpm, bars, count_in, beats_per_bar):
    beats = count_in + bars * beats_per_bar
    track = np.zeros(int((beats * 60 / bpm + MAX_LAG) * SR), dtype="float32")
    n = int(0.03 * SR)
    blip = np.sin(2 * np.pi * CLICK_HZ * np.arange(n) / SR) * np.hanning(n)
    for i in range(beats):
        downbeat = (i - count_in) % beats_per_bar == 0
        start = int(i * 60 / bpm * SR)
        track[start:start + n] = blip * (0.8 if downbeat else 0.35)
    return track


def find_lag(audio, clicks):
    """Delay in seconds of the clicks heard in `audio`, or None if they can't be heard."""
    band = butter(4, [CLICK_HZ - 400, CLICK_HZ + 400], "band", fs=SR, output="sos")
    match = np.abs(correlate(sosfiltfilt(band, audio), clicks, method="fft"))
    match = match[len(clicks) - 1:][:int(MAX_LAG * SR)]  # lags 0 .. MAX_LAG
    if match.max() <= 20 * np.median(match):  # "<=" so digital silence counts as not heard
        return None
    return match.argmax() / SR


def record(path, bpm, bars=4, count_in=4, beats_per_bar=4):
    """Record `bars` bars after a count-in and write them to `path` (beat 1 = sample 0)."""
    clicks = click_track(bpm, bars, count_in, beats_per_bar)
    audio = sd.playrec(clicks, samplerate=SR, channels=1, dtype="float32")
    reported = sum(sd.get_stream().latency)
    sd.wait()
    audio = audio[:, 0]

    # Beat 1 is where the click was heard. On headphones, fall back to the reported latency.
    lag = find_lag(audio, clicks)
    if lag is None:
        lag = min(max(reported - EXTRA_LATENCY, 0), MAX_LAG)
    audio = sosfiltfilt(butter(8, 3000, "low", fs=SR, output="sos"), audio)
    start = int((count_in * 60 / bpm + lag) * SR)
    take = audio[start:start + int(bars * beats_per_bar * 60 / bpm * SR)]
    if np.abs(take).max() < 1e-4:
        print("Warning: the take is silent. Check the microphone permission for your terminal.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, take, SR)
    return path
