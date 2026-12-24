import soundfile as sf
from melodies import BPM, MELODIES, heard, names, synth


def test_playback_matches_score(tmp_path):
    """WAV -> score -> played audio, which should transcribe to the same notes."""
    from cleanup import cleanup
    from play import SR, synthesize
    from score import render
    from transcribe import transcribe

    melody = MELODIES["octave_leap"]
    q = cleanup(transcribe(synth(tmp_path / "in.wav", melody)), BPM)
    svg, _, _ = render(q, BPM, out=tmp_path / "score")
    audio = synthesize(svg)
    assert 0.1 < abs(audio).max() <= 1
    assert abs(len(audio) / SR - q[-1][1] * 60 / BPM / 4) < 1.1  # tail allowed
    sf.write(tmp_path / "played.wav", audio, SR)
    assert heard(tmp_path / "played.wav", "pyin") == names(melody)
