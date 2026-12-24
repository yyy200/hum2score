import pytest
from melodies import MELODIES, heard, names, synth


@pytest.mark.parametrize("name", MELODIES)
def test_pyin_note_names(name, tmp_path):
    wav = synth(tmp_path / f"{name}.wav", MELODIES[name])
    assert heard(wav, "pyin") == names(MELODIES[name])
