import json
import re
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from melodies import heard  # first: puts the project on the path

import collect


@pytest.fixture
def url(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "HUMS", tmp_path)
    server = collect.Server(("127.0.0.1", 0), collect.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def send(url, data, query, method="POST"):
    return json.load(urlopen(Request(f"{url}/{query}", data=data, method=method)))


@pytest.mark.parametrize("style", collect.STYLES)
def test_send_and_delete(style, url, tmp_path):
    wav = urlopen(f"{url}/tune/twinkle").read()
    take = send(url, wav, f"take?tune=twinkle&singer=Nana&style={style}")["take"]
    label = json.loads((tmp_path / f"{take}.json").read_text())
    assert (label["tune"], label["singer"], label["style"]) == ("twinkle", "Nana", style)
    assert (tmp_path / f"{take}.wav").read_bytes() == wav
    send(url, None, f"take/{take}", "DELETE")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("query, data", [
    ("take?tune=nope&singer=Nana", b"x"), ("take?tune=twinkle", b"x"),
    ("take?tune=twinkle&singer=Nana&style=nope", b"x"),
    ("take?tune=twinkle&singer=Nana", b"not audio")])
def test_bad_takes_are_refused(url, tmp_path, query, data):
    with pytest.raises(HTTPError):
        send(url, data, query)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", collect.TUNES)
def test_sheet_shows_every_note(name):
    svg = collect.sheet(name)
    letters = re.findall(r">([A-G])</tspan>", svg)
    assert letters == [n[0] for n in collect.TUNES[name]["notes"].split()]
    assert svg.count("\u266d") == collect.TUNES[name]["notes"].count("b")
    assert 'class="tie' not in svg  # a tie would mean the bar lines are in the wrong place


@pytest.mark.parametrize("name", collect.TUNES)
def test_words_fit_the_notes(name):
    tune = collect.TUNES[name]
    syllables = re.split("[ -]", tune["words"].replace(" / ", " "))
    assert len(syllables) + tune["words"].count("~") == len(tune["notes"].split())


@pytest.mark.parametrize("name", collect.TUNES)
def test_reference_plays_the_right_notes(name, tmp_path):
    tune = collect.TUNES[name]
    (tmp_path / "ref.wav").write_bytes(collect.reference(tune))
    want = tune["notes"].replace("Bb", "A#").split()
    assert heard(tmp_path / "ref.wav", "pyin", tune["bpm"]) == want
