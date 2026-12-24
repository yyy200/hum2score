"""Clean raw notes and snap them to a rhythmic grid."""
from dataclasses import replace


def cleanup(notes, bpm, grid=4, min_len=0.08, min_conf=0.3, merge_gap=0.06, anchor_first=False):
    """Return [(start_step, end_step, midi)], with `grid` steps per beat."""
    step = 60 / bpm / grid
    notes = [replace(n) for n in sorted(notes, key=lambda n: n.start)
             if n.end - n.start >= min_len and n.conf >= min_conf]
    if anchor_first and notes:
        first = notes[0].start
        notes = [replace(n, start=n.start - first, end=n.end - first) for n in notes]
    notes = _one_voice(notes, min_len)
    _fix_octaves(notes)
    notes = _merge(notes, merge_gap)
    for a, b in zip(notes, notes[1:]):
        if b.start - a.end < step:
            a.end = b.start
    return _quantize(notes, step)


def _one_voice(notes, min_len):
    """Place notes strongest first, trimming each one around those already placed."""
    placed = []
    for n in sorted(notes, key=lambda n: (n.end - n.start) * n.conf, reverse=True):
        for p in placed:
            if n.start < p.end and p.start < n.end:
                if n.start < p.start:
                    n.end = p.start
                else:
                    n.start = p.end
        if n.end - n.start >= min_len:
            placed.append(n)
    return sorted(placed, key=lambda n: n.start)


def _fix_octaves(notes):
    for a, n, b in zip(notes, notes[1:], notes[2:]):
        if (n.end - n.start < 0.25 and abs(a.pitch - b.pitch) <= 4
                and min(abs(n.pitch - a.pitch), abs(n.pitch - b.pitch)) > 9):
            n.pitch += 12 * round(((a.pitch + b.pitch) / 2 - n.pitch) / 12)


def _merge(notes, merge_gap):
    merged = []
    for n in notes:
        if merged and n.pitch == merged[-1].pitch and n.start - merged[-1].end < merge_gap:
            merged[-1].end = n.end
        else:
            merged.append(n)
    return merged


def _quantize(notes, step):
    out, free = [], 0  # free = first step not yet taken
    for n in notes:
        start = max(int(n.start / step + 0.5), free)
        free = max(int(n.end / step + 0.5), start + 1)
        out.append((start, free, n.pitch))
    return out
