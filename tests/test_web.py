"""The online recording page, run locally with Cloudflare's own tools. Needs Node."""
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest
from melodies import heard  # noqa: F401  first: puts the project on the path

import collect
import web

pytestmark = pytest.mark.skipif(not shutil.which("npx"), reason="needs Node")


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    state = tmp_path_factory.mktemp("state")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(web, "WHERE", ["--local", "--persist-to", str(state)])
        web.build()
        web.schema()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = subprocess.Popen([*web.WRANGLER, "dev", "--port", str(port), "--persist-to", str(state)],
                                  cwd=web.WEB, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, start_new_session=True)
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urlopen(f"{url}/tunes")
                break
            except URLError:
                time.sleep(0.5)
        yield url
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(10)


@pytest.fixture
def hums(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "HUMS", tmp_path)
    return tmp_path


def call(url, method, path, code, data=None):
    try:
        return 200, json.load(urlopen(Request(f"{url}/{path}", data, {"X-Invite": code}, method=method)))
    except HTTPError as e:
        return e.code, json.load(e)


def send(url, code, data=None, query="tune=twinkle&singer=Nana&style=words"):
    data = data or collect.reference(collect.TUNES["twinkle"])
    return call(url, "POST", f"take?{query}", code, data)


def test_page_and_tunes_are_served(url):
    assert b"Record a tune" in urlopen(url).read()
    assert json.load(urlopen(f"{url}/tunes"))["invite"]
    tune = urlopen(f"{url}/tune/twinkle")
    assert tune.headers["Content-Type"] == "audio/wav"
    assert tune.read() == collect.reference(collect.TUNES["twinkle"])
    sheet = urlopen(f"{url}/sheet/twinkle")
    assert sheet.headers["Content-Type"] == "image/svg+xml"
    assert b"<svg" in sheet.read()


def test_take_reaches_hums_once(url, hums):
    code = web.invite("Nana's phone")
    assert call(url, "GET", "invite", code)[0] == 200
    take = send(url, code)[1]["take"]
    assert web.pull() == [take]
    assert (hums / f"{take}.wav").read_bytes() == collect.reference(collect.TUNES["twinkle"])
    label = json.loads((hums / f"{take}.json").read_text())
    assert (label["tune"], label["singer"], label["style"]) == ("twinkle", "Nana", "words")
    assert label["consent"] == web.CONSENT
    assert web.fetch(take) is None  # gone from Cloudflare
    assert web.pull() == []


def test_deleting_before_and_after_the_copy(url, hums):
    code = web.invite("Deleter")
    before, after = send(url, code)[1]["take"], send(url, code)[1]["take"]
    assert call(url, "DELETE", f"take/{before}", web.invite("Someone else"))[0] == 404
    assert call(url, "DELETE", f"take/{before}", code)[0] == 200
    assert web.pull() == [after]
    assert call(url, "DELETE", f"take/{after}", code)[0] == 200
    assert web.pull() == [] and not list(hums.iterdir())


def test_only_live_invites_work(url):
    code = web.invite("Leaked")
    assert web.revoke("Leaked") and not web.revoke("Leaked")
    for bad in ("", "guess", code):
        assert call(url, "GET", "invite", bad)[0] == 403
        assert send(url, bad)[0] == 403


def test_limit_holds_when_sending_at_once(url, hums):
    code = web.invite("Busy", takes=2)
    with ThreadPoolExecutor(6) as pool:
        replies = list(pool.map(lambda _: send(url, code)[0], range(6)))
    assert sorted(replies) == [200, 200, 403, 403, 403, 403]
    assert {"name": "Busy", "max": 2, "sent": 2} in web.invites()
    assert len(web.pull()) == 2


@pytest.mark.parametrize("data, query, status", [
    (b"not audio", "tune=twinkle&singer=Nana&style=hum", 400),
    (None, "tune=twinkle&singer=&style=hum", 400),
    (None, "tune=../x&singer=Nana&style=hum", 400),
    (None, "tune=twinkle&singer=Nana&style=nope", 400),
    (b"RIFF" + bytes(12_000_000), "tune=twinkle&singer=Nana&style=hum", 413)])
def test_bad_takes_are_refused(url, data, query, status):
    code = web.invite(f"Bad {query} {status} {data is None}")
    assert send(url, code, data, query)[0] == status


def test_recordings_cannot_be_read_online(url):
    code = web.invite("Reader")
    take = send(url, code)[1]["take"]
    for path in (f"take/{take}", take, "takes", "take"):
        assert call(url, "GET", path, code)[0] == 404
