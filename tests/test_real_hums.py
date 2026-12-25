"""Score the takes in hums/ that say which tune they are. Run directly to print the matches.

The takes are recordings of a voice, so git ignores them and these tests skip without them.
"""
import json
from pathlib import Path

import librosa
import pytest
import melodies  # noqa: F401  (puts the project on the path)
from report import match

from cleanup import cleanup
from transcribe import transcribe

ROOT = Path(__file__).parent.parent
TUNES = json.loads((ROOT / "tests/tunes.json").read_text())
FLOOR = {  # today's match %, so it can't get worse unnoticed
    "take-20261224-141445-fixed": 100, "take-20261224-141723-fixed": 92,
    "take-20261224-172651": 73, "take-20261224-173218": 75,
    "take-20261224-190025": 80,
}


def takes():
    for path in sorted((ROOT / "hums").glob("*.json")):
        info = json.loads(path.read_text())
        if info["tune"] in TUNES:
            yield path.with_suffix(".wav"), info


def score(wav, info):
    """Match % in whichever key it was hummed, and the notes heard."""
    got = [m for *_, m in cleanup(transcribe(wav), info["bpm"], info["grid"])]
    want = [int(librosa.note_to_midi(n)) for n in TUNES[info["tune"]]["notes"].split()]
    best = max(match([m + shift for m in want], got) for shift in range(-36, 37)) if got else 0
    return best, " ".join(librosa.midi_to_note(m, unicode=False) for m in got)


@pytest.mark.parametrize("wav, info", [pytest.param(*t, id=t[0].stem) for t in takes()
                                       if t[0].stem in FLOOR])
def test_real_hum(wav, info):
    pct, got = score(wav, info)
    assert pct >= FLOOR[wav.stem], got


if __name__ == "__main__":
    for wav, info in takes():
        pct, got = score(wav, info)
        print(f"{wav.stem:32}{info['tune']:24}{info.get('singer', ''):12}{pct:4.0f}%  got: {got}")
