"""Turn a WAV into a list of notes."""
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from math import inf
from pathlib import Path

import librosa
import numpy as np
import pretty_midi

SR, FMIN, FMAX, HOP = 22050, 65, 1000, 256
# pyin tuning. A frame is 11.6 ms.
MIN_FRAMES = 13   # shortest piece when cutting a sung line into notes
EDGE_FRAMES = 17  # shortest scoop or fall that counts as its own note
DIP = 0.5         # lower = fewer cuts between repeated notes
SPLIT_COST = 11   # higher = more wobble tolerated inside one note
OFF_KEY = 0.5     # semitones of doubt a note outside the key has to overcome
QUIET = 0.1       # sounds below this share of the loud parts are background
BLIP_FRAMES = 26  # longest stray sound to drop when it is far off the tune


@dataclass
class Note:
    start: float  # seconds
    end: float    # seconds
    pitch: int    # MIDI number
    conf: float   # 0..1


def transcribe(wav, engine="pyin"):
    return {"pyin": _pyin, "basic-pitch": _basic_pitch}[engine](wav)


def _pyin(wav):
    return cut_notes(*track(even_out(librosa.load(wav, sr=SR)[0])))


def even_out(y):
    """Undo a sudden volume change, which some phones make when they switch microphone mode.

    The switch shows as a moment of pure digital silence with a much quieter side.
    """
    parts, start = [], 0
    for a, b in [*_runs(np.abs(y) < 2e-5), (len(y), len(y))]:
        if b - a >= 0.04 * SR or a == len(y):
            if a - start >= SR:
                parts.append(slice(start, a))
            start = b
    levels = [np.percentile(librosa.feature.rms(y=y[p])[0], 90) for p in parts]
    y = y.copy()
    for part, level in zip(parts, levels):
        if 4 < max(levels) / level < 40:  # quieter still is a silent room, not a voice
            y[part] *= max(levels) / level
    return y


def track(y):
    """Pitch (MIDI, nan if unvoiced), voiced, clarity and loudness for each frame of `y`."""
    f0, voiced, clarity = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, hop_length=HOP)
    return librosa.hz_to_midi(f0), voiced, clarity, loudness(y)


def loudness(y):
    return librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]


def cut_notes(midi, voiced, clarity, loud):
    """Cut where the voice re-articulates or changes pitch, then give each piece one pitch."""
    cuts = sorted(_dips(clarity, 0.5) + _dips(loud, 0.2 * np.percentile(loud, 90)))

    pieces = []  # (first frame, end frame, pitch, continues the previous piece)
    for a, b in _runs(voiced):
        edges = [a]
        for cut in cuts:
            if cut - edges[-1] >= MIN_FRAMES and b - cut >= MIN_FRAMES:
                edges.append(cut)
        for a, b in zip(edges, [*edges[1:], b]):
            for i, j in _flat_parts(midi[a:b]):
                c = clarity[a + i:a + j]
                pitch = np.median(midi[a + i:a + j][c >= np.median(c)])  # the clearest half
                pieces.append((a + i, a + j, pitch, i > 0))
    pieces = _tidy(pieces, loud)
    if not pieces:
        return []

    notes = []
    pitches = _snap([p[2] for p in pieces], [p[1] - p[0] for p in pieces])
    for (a, b, _, joined), pitch in zip(pieces, pitches):
        if joined and notes and notes[-1][1:] == [a, pitch]:
            notes[-1][1] = b
        else:
            notes.append([a, b, pitch])
    return [Note(float(a * HOP / SR), float(b * HOP / SR), int(p), float(clarity[a:b].mean()))
            for a, b, p in notes]


def _tidy(pieces, loud):
    """Drop sounds that aren't the tune."""
    floor = QUIET * np.percentile(loud, 90)
    pieces = [p for p in pieces if loud[p[0]:p[1]].mean() >= floor]
    # A blip far from both its neighbours is a breath or a tracking slip.
    return [p for i, p in enumerate(pieces)
            if not (0 < i < len(pieces) - 1 and p[1] - p[0] < BLIP_FRAMES
                    and min(abs(p[2] - pieces[i - 1][2]), abs(p[2] - pieces[i + 1][2])) > 8)]


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _dips(curve, floor):
    """Frames where `curve` halves between two peaks above `floor`: a new note, same breath."""
    n, w = len(curve), 16
    before = np.array([curve[max(0, i - w):i + 1].max() for i in range(n)])
    after = np.array([curve[i:i + w + 1].max() for i in range(n)])
    peak = np.minimum(before, after)
    return [a + int(curve[a:b].argmin())
            for a, b in _runs((curve <= DIP * peak) & (peak >= floor))]


def _flat_parts(midi):
    return _flat_parts_of(tuple(midi.tolist()))


@lru_cache(4096)  # the live page asks about the same finished notes again and again
def _flat_parts_of(midi):
    """Split a pitch curve into flat parts: least distance to each median, plus a cost per split."""
    n = len(midi)
    if n < 2 * MIN_FRAMES:
        return [(0, n)]
    curve = np.array(midi)
    cost, prev = [inf] * (n + 1), [0] * (n + 1)
    cost[0] = 0
    for j in range(MIN_FRAMES, n + 1):
        spreads = list(_spreads(midi[j - 1::-1]))[::-1]
        starts = [0, *range(MIN_FRAMES, j - MIN_FRAMES + 1)]
        good_enough = min(cost[i] + spreads[i] for i in starts) + 1e-6
        for i in starts:
            if cost[i] + spreads[i] <= good_enough:  # ties are common, so settle them exactly
                part = curve[i:j]
                c = cost[i] + np.abs(part - np.median(part)).sum() + SPLIT_COST
                if c < cost[j]:
                    cost[j], prev[j] = c, i
    parts, j = [], n
    while j:
        parts.append((prev[j], j))
        j = prev[j]
    parts.reverse()
    # A short first or last part is a scoop into the note or a fall out of it.
    if len(parts) > 1 and parts[-1][1] - parts[-1][0] < EDGE_FRAMES:
        parts[-2:] = [(parts[-2][0], n)]
    if len(parts) > 1 and parts[0][1] < EDGE_FRAMES:
        parts[:2] = [(0, parts[1][1])]
    return parts


def _spreads(values):
    """Total distance to the median of the first 1, 2, 3 ... values."""
    low, high, below, above = [], [], 0.0, 0.0  # heaps of the smaller and larger half, and their sums
    for x in values:
        if low and x > -low[0]:
            heappush(high, x)
            above += x
        else:
            heappush(low, -x)
            below += x
        if len(low) > len(high) + 1:
            x = -heappop(low)
            heappush(high, x)
            below, above = below - x, above + x
        elif len(high) > len(low):
            x = heappop(high)
            heappush(low, -x)
            below, above = below + x, above - x
        yield above - below - (low[0] if len(low) > len(high) else 0)


def _snap(pitches, weights):
    """Round to semitones, using the tuning and major/minor key that fit all the notes best."""
    pitches, weights = np.array(pitches), np.array(weights)
    best = (np.inf, None)
    for tuning in np.linspace(-0.5, 0.45, 20):
        x = pitches - tuning
        near = np.round(x)[:, None] + [-1, 0, 1]
        for tonic in range(12):
            off_key = ~np.isin((near - tonic) % 12, [0, 2, 4, 5, 7, 9, 11])
            cost = np.abs(x[:, None] - near) + OFF_KEY * off_key
            total = np.average(cost.min(1), weights=weights) + 0.1 * abs(tuning)
            if total < best[0] - 1e-9:
                best = (total, near[np.arange(len(x)), cost.argmin(1)])
    return best[1].astype(int)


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
