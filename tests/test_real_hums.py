"""Score the takes in hums/ that say which tune they are. Run directly to print the matches.

The takes are recordings of a voice, so git ignores them and these tests skip without them.
"""
import json
from collections import defaultdict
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
    want = [int(librosa.note_to_midi(n)) for n in (info.get("notes") or TUNES[info["tune"]]["notes"]).split()]
    best = max(match([m + shift for m in want], got) for shift in range(-36, 37)) if got else 0
    return best, " ".join(librosa.midi_to_note(m, unicode=False) for m in got)


@pytest.mark.parametrize("wav, info", [pytest.param(*t, id=t[0].stem) for t in takes()
                                       if t[0].stem in FLOOR])
def test_real_hum(wav, info):
    pct, got = score(wav, info)
    assert pct >= FLOOR[wav.stem], got


@pytest.mark.parametrize("style, floor", [("hum", 79.5), ("da", 70)])
def test_family_average(style, floor):
    """Takes sent from phones that evening. "off_tune" marks ones too far from the tune to judge."""
    found = [(wav, info) for wav, info in takes()
             if "phone-20261224" < wav.stem < "phone-20261224-2017" and not info.get("off_tune")
             and info.get("style", "hum") == style]
    if not found:
        pytest.skip("the family takes are not on this computer")
    assert sum(score(*t)[0] for t in found) / len(found) >= floor


if __name__ == "__main__":
    by_singer = defaultdict(list)
    for wav, info in takes():
        pct, got = score(wav, info)
        group = f"{info.get('singer', 'mac')}, {info.get('style', 'hum')}"
        by_singer[group + (", off tune" if info.get("off_tune") else "")].append(pct)
        print(f"{wav.stem:32}{info['tune']:24}{info.get('singer', ''):12}{pct:4.0f}%  got: {got}")
    for singer, pcts in by_singer.items():
        print(f"{singer:20}{len(pcts):3} takes  {sum(pcts) / len(pcts):4.0f}%")
