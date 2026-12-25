"""Collect hums from phones on the same Wi-Fi: pick a tune, hear it, sing it, send it to hums/.

Phones only allow the microphone over HTTPS, so this makes its own certificate. Each phone
warns about it once.
"""
import io
import json
import re
import secrets
import socket
import ssl
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pretty_midi
import soundfile as sf
from music21.musicxml.m21ToXml import GeneralObjectExporter

from play import tone
from score import engrave, to_svg

ROOT = Path(__file__).parent
HUMS = ROOT / "hums"
CERT = ROOT / ".cert"
PORT = 8443
MAX_BYTES = 20_000_000  # about 3 minutes
CONSENT = "Keep this recording on this Mac to test and improve hum2score."
STYLES = ("hum", "da", "words", "piano")
TUNES = {name: tune for name, tune in json.loads((ROOT / "tests/tunes.json").read_text()).items()
         if "beats" in tune}
# In the file, "-" splits syllables, "~" holds one for an extra note and "/" starts a new line.
WORDS = {name: re.sub("[-~]", "", tune["words"]).replace(" / ", "\n") for name, tune in TUNES.items()}


def reference(tune):
    """The tune as a WAV."""
    pm, voice, t = pretty_midi.PrettyMIDI(), pretty_midi.Instrument(0), 0
    for name, beats in zip(tune["notes"].split(), tune["beats"].split()):
        end = t + float(beats) * 60 / tune["bpm"]
        voice.notes.append(pretty_midi.Note(100, pretty_midi.note_name_to_number(name), t, end - 0.05))
        t = end
    pm.instruments.append(voice)
    wav = io.BytesIO()
    sf.write(wav, 0.5 * pm.synthesize(fs=22050, wave=tone), 22050, format="WAV")
    return wav.getvalue()


@lru_cache
def sheet(name):
    """The tune as sheet music for a phone screen, with letter names under the notes."""
    tune, grid = TUNES[name], 4
    # A pickup goes at the end of the first bar, after a rest.
    pos = grid * (int(tune["ts"][0]) - tune["pickup"]) if "pickup" in tune else 0
    q = []
    for note, beats in zip(tune["notes"].split(), tune["beats"].split()):
        end = pos + round(float(beats) * grid)
        q.append((pos, end, pretty_midi.note_name_to_number(note)))
        pos = end
    score = engrave(q, tune["bpm"], tune["ts"], tune["key"], grid, low=False)
    for note in score.recurse().notes:
        note.lyric = note.pitch.name.replace("-", "\u266d")
    xml = GeneralObjectExporter(score).parse().decode()
    return to_svg(xml, pageWidth=850, lyricSize=5.5, pageMarginLeft=20, pageMarginRight=20, header="none",
                  footer="none", svgViewBox=True)


def save(wav, tune, singer, style="hum", take=None, sent=None, consent=CONSENT):
    """Check a take and store it with its label. Returns its id. web.py passes the last three."""
    singer = " ".join(singer.split())[:40]
    if tune not in TUNES or not singer or style not in STYLES:
        raise ValueError("Pick a tune and enter a name.")
    try:
        audio, sr = sf.read(io.BytesIO(wav))
    except sf.LibsndfileError:
        raise ValueError("That isn't a WAV recording.")
    if len(audio) < sr or np.abs(audio).max() < 0.003:
        raise ValueError("That was too short or too quiet. Please try again.")
    sent = sent or datetime.now()
    take = take or f"phone-{sent:%Y%m%d-%H%M%S}-{secrets.token_hex(4)}"
    label = {"bpm": TUNES[tune]["bpm"], "grid": 4, "tune": tune, "singer": singer, "style": style,
             "consent": consent, "sent": sent.isoformat(timespec="seconds")}
    HUMS.mkdir(exist_ok=True)
    (HUMS / f"{take}.wav").write_bytes(wav)
    (HUMS / f"{take}.json").write_text(json.dumps(label, ensure_ascii=False))
    return take


def delete(take):
    if not re.fullmatch(r"(phone|web)-\d{8}-\d{6}-[0-9a-f]{8}", take):
        raise ValueError("Not found")
    for ext in ("wav", "json"):
        (HUMS / f"{take}.{ext}").unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def setup(self):
        if isinstance(self.request, ssl.SSLSocket):  # here, so a slow phone only blocks itself
            self.request.settimeout(self.timeout)
            self.request.do_handshake()
        super().setup()

    def reply(self, body, kind="application/json", status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.reply((ROOT / "collect.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/tunes":
            self.reply({"consent": CONSENT, "words": WORDS,
                        "tunes": {k: t["title"] for k, t in TUNES.items()}})
        elif path.startswith("/tune/") and path[6:] in TUNES:
            self.reply(reference(TUNES[path[6:]]), "audio/wav")
        elif path.startswith("/sheet/") and path[7:] in TUNES:
            self.reply(sheet(path[7:]).encode(), "image/svg+xml")
        else:
            self.reply({"error": "Not found"}, status=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BYTES:
            return self.reply({"error": "That recording is too long."}, status=413)
        query = parse_qs(urlparse(self.path).query)
        try:
            take = save(self.rfile.read(size), query.get("tune", [""])[0], query.get("singer", [""])[0],
                        query.get("style", ["hum"])[0])
        except ValueError as e:
            return self.reply({"error": str(e)}, status=400)
        print(f"saved hums/{take}.wav")
        self.reply({"take": take})

    def do_DELETE(self):
        """Only the phone that sent a take knows its id."""
        take = self.path.removeprefix("/take/")
        try:
            delete(take)
        except ValueError as e:
            return self.reply({"error": str(e)}, status=404)
        print(f"deleted hums/{take}.wav")
        self.reply({})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), OSError):  # phones drop connections all the time
            super().handle_error(request, client_address)


def address():
    """This Mac's address on the local network (connecting a UDP socket sends nothing)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]


def certificate(ip):
    cert, key = CERT / f"{ip}.pem", CERT / f"{ip}.key"
    if not cert.exists():
        CERT.mkdir(mode=0o700, exist_ok=True)
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                        "-keyout", key, "-out", cert, "-subj", "/CN=hum2score",
                        "-addext", f"subjectAltName=IP:{ip}",
                        "-addext", "extendedKeyUsage=serverAuth"], check=True, capture_output=True)
    return cert, key


if __name__ == "__main__":
    ip = address()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(*certificate(ip))
    server = Server(("0.0.0.0", PORT), Handler)
    server.socket = tls.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    print(f"On a phone on the same Wi-Fi, open https://{ip}:{PORT}\nCtrl-C stops.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
