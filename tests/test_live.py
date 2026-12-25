"""Stream sound into a live take in small pieces, as the page does."""
import io
import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import librosa
import numpy as np
import pytest
import soundfile as sf
from melodies import BPM, MELODIES
from test_hum import expected, hum

import live
from record import click_track

SR = 22050
LAG = 0.2


def stream(take, audio, size=4096):
    """Feed `audio` in pieces; return the SVGs that came back."""
    return [svg for i in range(0, len(audio), size) if (svg := take.add(audio[i:i + size]))]


def names(take):
    return [librosa.midi_to_note(m, unicode=False) for *_, m in take.q]


def test_notes_appear_while_singing():
    take, audio = live.Take(SR, BPM), hum(MELODIES["ode_to_joy"])
    half = len(audio) // 2
    assert stream(take, audio[:half])
    assert names(take)[:3] == expected(MELODIES["ode_to_joy"])[:3]
    stream(take, np.r_[audio[half:], np.zeros(SR // 2)])
    assert names(take) == expected(MELODIES["ode_to_joy"])


def test_microphone_that_starts_quiet(tmp_path):
    """Some switch volume a few seconds in, with a moment of digital silence."""
    audio = np.r_[hum(MELODIES["ode_to_joy"]), np.zeros(SR // 2)]
    switch = int(3.05 * SR)
    audio[:switch] *= 0.05
    audio[switch - SR // 20:switch] = 0
    take = live.Take(SR, BPM)
    stream(take, audio)
    assert names(take) == expected(MELODIES["ode_to_joy"])
    take.finish(tmp_path / "hums", tmp_path / "out")
    assert names(take) == expected(MELODIES["ode_to_joy"])


@pytest.mark.parametrize("rate", [22050, 48000])
@pytest.mark.parametrize("leak", [0.3, 0.01, 0])  # speakers, quiet speakers, headphones
def test_lines_up_with_the_click(leak, rate, tmp_path):
    first_click, beats = 0.35, 4
    clicks = click_track(BPM, 3, beats, beats)
    mic = np.zeros(int((first_click + LAG) * SR) + len(clicks))
    mic[int((first_click + LAG) * SR):][:len(clicks)] += leak * clicks
    voice = hum(MELODIES["twinkle"])
    mic[int((first_click + LAG + beats * 60 / BPM) * SR):][:len(voice)] += voice
    take = live.Take(rate, BPM, grid=2, click=first_click, latency=LAG)
    stream(take, librosa.resample(mic, orig_sr=SR, target_sr=rate))
    assert names(take) == expected(MELODIES["twinkle"])

    done = take.finish(tmp_path / "hums", tmp_path / "out")
    svg, name = done["svg"], done["name"]
    assert len(done["times"]) == svg.count('class="note"')
    assert [round(a / 60 * BPM) for a, _ in done["times"]] == [0, 1, 2, 3, 4, 5, 6]
    assert "<svg" in svg and names(take) == expected(MELODIES["twinkle"])
    assert [start / 2 for start, _, _ in take.q] == [0, 1, 2, 3, 4, 5, 6]
    assert sf.info(tmp_path / "hums" / f"{name}.wav").samplerate == SR
    assert json.loads((tmp_path / "hums" / f"{name}.json").read_text())["bpm"] == BPM


def test_silence_saves_nothing(tmp_path):
    take = live.Take(SR, BPM)
    assert not stream(take, np.zeros(2 * SR))
    assert take.finish(tmp_path / "hums", tmp_path / "out") is None
    assert not list(tmp_path.iterdir())


def test_every_note_head_has_a_time(tmp_path):
    """Including notes written as two tied heads, within a bar or across a bar line."""
    q = [(0, 5, 60), (6, 11, 62), (14, 18, 64)]
    svg, xml, _ = live.render(q, BPM, out=str(tmp_path / "score"))
    times = live.head_times(xml, BPM)
    assert len(times) == Path(svg).read_text().count('class="note"') > len(q)
    assert times[-1][1] == pytest.approx(18 / 4 * 60 / BPM)


@pytest.fixture
def url(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "ROOT", tmp_path)
    (tmp_path / "live.html").write_bytes((Path(live.__file__).parent / "live.html").read_bytes())
    monkeypatch.setattr(live.Take.finish, "__defaults__", (tmp_path / "hums", tmp_path / "out"))
    server = live.ThreadingHTTPServer(("127.0.0.1", 0), live.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def post(url, data, **headers):
    return json.load(urlopen(Request(url, data=data, headers=headers, method="POST")))


def test_page_and_server(url):
    assert b"Sheet music" in urlopen(url).read()
    take = post(f"{url}/start", json.dumps({"rate": SR, "bpm": BPM}).encode())["id"]
    voice = hum(MELODIES["octave_leap"]).astype("<f4")
    assert "<svg" in post(f"{url}/sound?id={take}", voice.tobytes())["svg"]
    done = post(f"{url}/stop?id={take}", b"")
    score, sr = sf.read(io.BytesIO(urlopen(f"{url}/score/{done['name']}.wav").read()))
    assert abs(score).max() > 0.1 and len(score) / sr >= done["times"][-1][1] - 0.1
    voiced, sr = sf.read(io.BytesIO(urlopen(f"{url}/voice/{done['name']}.wav").read()))
    assert 0 <= done["first"] < 0.2 and len(voiced) / sr == pytest.approx(len(voice) / SR, abs=0.1)
    with pytest.raises(HTTPError):
        urlopen(f"{url}/score/take-20000101-000000.wav")
    for path, headers in [("start", {"Origin": "https://example.com"}), ("sound?id=999", {})]:
        with pytest.raises(HTTPError):
            post(f"{url}/{path}", b"{}", **headers)


@pytest.mark.parametrize("bad", [{"ts": "7/8"}, {"ts": "x"}, {"bpm": 0}, {"key": "H"}, {"grid": 5}])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        live.Take(**{"rate": SR, "bpm": BPM, **bad})
