"""Hum-like input: a low, wobbly, out-of-tune voice, and the click leaking into the mic."""
import librosa
import numpy as np
import pytest
import soundfile as sf
from melodies import BPM, MELODIES, SR, heard, names


def hum(melody, bpm=BPM, detune=0.3, wobble=0.4, transpose=-14, seed=0):
    """Sing `melody` legato: vibrato, a scoop into each note and only a short dip between notes."""
    rng = np.random.default_rng(seed)
    pitch, level = [], []
    for name, beats in melody:
        n = round(beats * 60 / bpm * SR)
        t = np.arange(n) / SR
        midi = librosa.note_to_midi(name) if name else 60
        scoop = -1.0 * np.exp(-t / 0.03)
        vibrato = wobble * np.sin(2 * np.pi * rng.uniform(3, 5) * t + rng.uniform(0, 6))
        pitch.append(midi + transpose + detune + rng.normal(0, 0.1) + scoop + vibrato)
        edge = np.minimum(t, t[-1] - t)
        level.append(np.clip(edge / 0.03, 0.03, 1) if name else np.zeros(n))
    phase = 2 * np.pi * np.cumsum(librosa.midi_to_hz(np.concatenate(pitch))) / SR
    voice = sum(np.sin(k * phase) / k ** 1.5 for k in range(1, 8))
    return 0.1 * voice * np.concatenate(level) + rng.normal(0, 0.0005, len(phase))


def expected(melody, transpose=-14):
    return [librosa.midi_to_note(librosa.note_to_midi(n) + transpose, unicode=False)
            for n in names(melody)]


@pytest.mark.parametrize("name", MELODIES)
def test_wobbly_voice(name, tmp_path):
    sf.write(tmp_path / "hum.wav", hum(MELODIES[name]), SR)
    assert heard(tmp_path / "hum.wav", "pyin") == expected(MELODIES[name])


def test_quiet_background_is_ignored(tmp_path):
    other = 0.03 * hum([("C5", 2)], transpose=0)
    sf.write(tmp_path / "hum.wav", np.concatenate([other, hum(MELODIES["twinkle"]), other]), SR)
    assert heard(tmp_path / "hum.wav", "pyin") == expected(MELODIES["twinkle"])


def test_phone_that_starts_quiet(tmp_path):
    """Some phones record 25 dB too quietly, drop out for 0.1 s, then record normally."""
    audio = hum(MELODIES["twinkle"])
    switch = int(3 * 60 / BPM * SR)  # between two notes
    audio[:switch] *= 0.05
    audio[switch - int(0.03 * SR):switch + int(0.03 * SR)] = 0
    sf.write(tmp_path / "hum.wav", audio, SR)
    assert heard(tmp_path / "hum.wav", "pyin") == expected(MELODIES["twinkle"])


@pytest.mark.parametrize("leak", [0.3, 0.01, 0])  # speakers, quiet speakers, headphones
def test_record_lines_up_with_the_click(leak, tmp_path, monkeypatch):
    import record
    from cleanup import cleanup
    from transcribe import transcribe

    lag = 0.28
    voice = np.concatenate([np.zeros(int((4 * 60 / BPM + lag) * SR)), hum(MELODIES["twinkle"])])

    def playrec(clicks, **kwargs):
        mic = np.zeros(len(clicks))
        mic[int(lag * SR):] += leak * clicks[:len(clicks) - int(lag * SR)]
        mic[:len(voice)] += voice[:len(mic)]
        return mic[:, None].astype("float32")

    stream = type("Stream", (), {"latency": (lag, record.EXTRA_LATENCY)})
    monkeypatch.setattr(record.sd, "playrec", playrec)
    monkeypatch.setattr(record.sd, "get_stream", lambda: stream)
    monkeypatch.setattr(record.sd, "wait", lambda: None)

    wav = record.record(tmp_path / "take.wav", BPM, bars=2)
    q = cleanup(transcribe(wav), BPM, grid=2)
    assert [librosa.midi_to_note(m, unicode=False) for *_, m in q] == expected(MELODIES["twinkle"])
    assert [start / 2 for start, _, _ in q] == [0, 1, 2, 3, 4, 5, 6]
