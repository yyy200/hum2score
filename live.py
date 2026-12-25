"""Sing and watch the notes appear: a page on this Mac that writes the score as you go.

The page sends the microphone here in small pieces. Each piece extends the pitch track, and the
whole tune so far is cut into notes and engraved again, so earlier notes can still correct
themselves. Stop runs the same steps as `cli.py record` on the full take and saves it.
"""
import io
import json
import re
import threading
import webbrowser
from datetime import datetime
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import soxr
from music21 import bar, converter, key as m21key, note, stream
from music21.musicxml.m21ToXml import GeneralObjectExporter
from scipy.signal import butter, sosfilt

from cleanup import cleanup
from play import SR as PLAY_SR, synthesize
from record import MAX_LAG, click_track, find_lag
from score import engrave, is_low, parse_key, render, to_svg
from transcribe import HOP, SR, cut_notes, even_out, loudness, track

ROOT = Path(__file__).parent
PORT = 8765
MAX_SECONDS = 180
CONTEXT = 86  # frames of earlier sound the pitch tracker gets to settle on (1 s)
TAIL = 26     # newest frames, tracked again next time because their pitch can still change (0.3 s)
KEY_AFTER = 8  # notes to hear before showing a key signature


class Take:
    """One recording in progress."""

    def __init__(self, rate, bpm, ts="4/4", key=None, grid=4, click=None, latency=0.0):
        """`click` is when the first count-in click plays, in seconds after the first sample.
        None means no clicks: the first note lands on beat 1."""
        beats = Fraction(ts) * 4
        if beats.denominator != 1 or not 0 < beats <= 12:
            raise ValueError(f"The time signature needs a whole number of quarter notes, not {ts}.")
        if not (8000 <= rate <= 192000 and 30 <= bpm <= 240 and grid in (1, 2, 3, 4, 6, 8)):
            raise ValueError("Those settings are out of range.")
        if key:
            parse_key(key)
        self.bpm, self.ts, self.key, self.grid = bpm, ts, key or None, grid
        self.click, self.latency = click, latency
        self.beats, self.count_in = int(beats), count_in(int(beats))
        self.resampler = soxr.ResampleStream(rate, SR, 1, dtype="float32")
        self.lowpass = butter(8, 3000, "low", fs=SR, output="sos")  # takes the click out
        self.memory = np.zeros((len(self.lowpass), 2))
        self.raw = self.y = np.zeros(0, "float32")
        self.origin = 0 if click is None else None  # sample where the transcription starts
        self.lead = 0.0       # seconds from there to beat 1
        self.done = [np.zeros(0)] * 4  # settled part of the pitch track
        self.q, self.shown = [], None
        self.first = 0.0      # where beat 1 is in the saved recording, in seconds
        self.look, self.look_after = (None, None), KEY_AFTER  # (key, bass clef?) on the page

    def add(self, chunk):
        """Take in more sound. Returns the new SVG, or None if the notes haven't changed."""
        self._append(self.resampler.resample_chunk(np.asarray(chunk, "float32")))
        if self.origin is None and not self._find_beat_one():
            return None
        y = self.y[self.origin:]
        if len(y) < SR // 4:
            return None
        settled = len(self.done[0])
        first = max(0, settled - CONTEXT)
        new = [curve[settled - first:] for curve in track(y[first * HOP:])]
        curves = [np.concatenate(pair) for pair in zip(self.done, new)]
        keep = max(settled, len(curves[0]) - TAIL)
        self.done = [curve[:keep] for curve in curves]
        # Pitch ignores volume, but a microphone that switches volume would hide the quieter notes.
        self.q = self._notes([*curves[:3], loudness(even_out(self.y)[self.origin:])])
        if not self.q or self.q == self.shown:
            return None
        self.shown = self.q
        return self._draw()

    def finish(self, hums=ROOT / "hums", out=ROOT / "out"):
        """Transcribe the whole take in one go and save it.

        Returns what the page needs to show and play it, or None."""
        self._append(self.resampler.resample_chunk(np.zeros(0, "float32"), last=True))
        if self.origin is None and not self._find_beat_one(last=True):
            return None
        y = self.y[self.origin:]
        if len(y) < SR // 2:
            return None
        self.q = self._notes(track(even_out(self.y)[self.origin:]))
        if not self.q:
            return None
        name = f"take-{datetime.now():%Y%m%d-%H%M%S}"
        hums.mkdir(exist_ok=True)
        sf.write(hums / f"{name}.wav", y[int(self.lead * SR):], SR)
        settings = {"bpm": self.bpm, "grid": self.grid, "tune": None}
        (hums / f"{name}.json").write_text(json.dumps(settings))
        _, xml, _ = render(self.q, self.bpm, self.ts, self.key, str(out / name), self.grid)
        return {"svg": to_svg(Path(xml).read_text(), svgViewBox=True), "name": name,
                "times": head_times(xml, self.bpm), "first": self.first}

    def _append(self, audio):
        if not len(audio):
            return
        quiet, self.memory = sosfilt(self.lowpass, audio, zi=self.memory)
        self.raw = np.concatenate([self.raw, audio])
        self.y = np.concatenate([self.y, quiet.astype("float32")])

    def _find_beat_one(self, last=False):
        """Work out the delay from the count-in as the mic heard it, all but its last click."""
        beat = 60 / self.bpm
        length = int((self.count_in - 1) * beat * SR)
        heard = self.raw[int(self.click * SR):][:length + int(MAX_LAG * SR)]
        if len(heard) < length + int(MAX_LAG * SR):
            return False
        clicks = click_track(self.bpm, 0, self.count_in, self.beats)[:length]
        lag = find_lag(heard, clicks)
        if lag is None:  # headphones
            lag = min(max(self.latency, 0), MAX_LAG)
        # Start half a beat early, so a note sung slightly too soon still counts.
        self.lead = beat / 2
        self.origin = int((self.click + self.count_in * beat + lag - self.lead) * SR)
        return True

    def _notes(self, curves):
        notes = cut_notes(*curves)
        for n in notes:
            n.start, n.end = n.start - self.lead, n.end - self.lead
        notes = [n for n in notes if n.end > 0]
        if self.click is None:  # the first note that cleanup() keeps
            self.first = min((n.start for n in notes if n.end - n.start >= 0.08 and n.conf >= 0.3), default=0.0)
        return cleanup(notes, self.bpm, self.grid, anchor_first=self.click is None)

    def _draw(self):
        # Deciding the key and clef on every update would make the page jump about.
        if len(self.q) >= self.look_after:
            self.look, self.look_after = (None, None), 2 * len(self.q)
        key, low = self.look
        if low is None:
            low = is_low(self.q)
        if not (self.key or key) and len(self.q) < KEY_AFTER:
            key = m21key.Key("C")
        score = engrave(self.q, self.bpm, self.ts, self.key or key, self.grid, low=low)
        if len(self.q) >= KEY_AFTER:
            self.look = (score.recurse().getElementsByClass(m21key.Key).first(), low)
        # The tune isn't over: no closing bar line, and no rests where the next notes will go.
        last = score.recurse().getElementsByClass(stream.Measure).last()
        last.rightBarline = bar.Barline("regular")
        for rest in last.recurse().getElementsByClass(note.Rest):
            if rest.offset >= max((n.offset for n in last.recurse().notes), default=0):
                rest.style.hideObjectOnPrint = True
        return to_svg(GeneralObjectExporter(score).parse().decode(), svgViewBox=True)


def count_in(beats):
    """Quarter notes to count in: a bar, or two if the bar is short."""
    return beats if beats >= 4 else 2 * beats


def head_times(xml, bpm):
    """Start and end in seconds of each note head in a MusicXML file, in order.

    Read from the file, because writing it splits some notes into tied ones."""
    heads = converter.parse(xml).flatten().notes
    return [(float(n.offset * 60 / bpm), float((n.offset + n.quarterLength) * 60 / bpm)) for n in heads]


def sound_of(kind, name):
    """A WAV of the score as written, or of the voice as recorded."""
    if kind == "voice":
        return (ROOT / "hums" / f"{name}.wav").read_bytes()
    wav = io.BytesIO()
    sf.write(wav, synthesize(ROOT / "out" / f"{name}.mid"), PLAY_SR, format="WAV")
    return wav.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps the connection open between pieces of sound
    take, take_id, lock = None, 0, threading.Lock()

    def reply(self, body, kind="application/json", status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Only this page may talk to us, not some other site open in the browser."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return (host.rsplit(":", 1)[0] in ("localhost", "127.0.0.1")
                and origin in (None, f"http://{host}"))

    def do_GET(self):
        path = urlparse(self.path).path
        if not self.local():
            return self.reply({"error": "Not allowed"}, status=403)
        if path == "/":
            return self.reply((ROOT / "live.html").read_bytes(), "text/html; charset=utf-8")
        file = re.fullmatch(r"/out/(take-\d{8}-\d{6}\.(musicxml|mid|svg))", path)
        if file and (ROOT / "out" / file[1]).exists():
            return self.reply((ROOT / "out" / file[1]).read_bytes(), "application/octet-stream")
        sound = re.fullmatch(r"/(score|voice)/(take-\d{8}-\d{6})\.wav", path)
        if sound:
            try:
                return self.reply(sound_of(*sound.groups()), "audio/wav")
            except FileNotFoundError:
                pass
        self.reply({"error": "Not found"}, status=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.local() or not 0 <= size <= 50_000_000:
            self.close_connection = True
            return self.reply({"error": "Not allowed"}, status=403)
        body = self.rfile.read(size)
        url = urlparse(self.path)
        try:
            with Handler.lock:
                answer = self.act(url.path, parse_qs(url.query), body)
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as e:
            return self.reply({"error": str(e) or "Bad request"}, status=400)
        self.reply(answer)

    def act(self, path, query, body):
        if path == "/start":
            Handler.take = Take(**json.loads(body))
            Handler.take_id += 1
            return {"id": Handler.take_id}
        if Handler.take is None or query.get("id") != [str(Handler.take_id)]:
            raise ValueError("This take has ended, perhaps because another tab started one.")
        take = Handler.take
        if path == "/sound":
            svg = take.add(np.frombuffer(body, "<f4"))
            return {"svg": svg, "full": len(take.y) > MAX_SECONDS * SR}
        if path == "/stop":
            Handler.take = None
            return take.finish() or {"svg": None, "name": None}
        raise ValueError("Not found")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    print(f"Sing at http://localhost:{PORT}\nCtrl-C stops.", flush=True)
    webbrowser.open(f"http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
