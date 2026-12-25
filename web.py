"""Run the invite-only recording page on Cloudflare, and copy its takes into hums/.

  uv run web.py deploy                    put the page online, or update it
  uv run web.py invite Nana               make a private link (--takes 60 sets its limit)
  uv run web.py invites                   list the links and how much each has sent
  uv run web.py revoke Nana               switch a link off
  uv run web.py pull                      copy new takes into hums/ and remove them from Cloudflare

Needs Node, and `npx wrangler login` once.
"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import collect

WEB = collect.ROOT / "web"
URL = WEB / ".url"
WRANGLER = ["npx", "--yes", "wrangler@4"]
WHERE = ["--remote"]
CONSENT = ("Keep this recording to test and improve hum2score. It passes through Cloudflare and is then "
           "kept on a private computer. To have it deleted later, ask whoever invited you.")
HEADERS = """/*
  X-Robots-Tag: noindex
  X-Frame-Options: DENY
  Referrer-Policy: no-referrer
/tunes
  Content-Type: application/json
/tune/*
  Content-Type: audio/wav
/sheet/*
  Content-Type: image/svg+xml
"""


def wrangler(*args):
    done = subprocess.run([*WRANGLER, *args], cwd=WEB, capture_output=True)
    if done.returncode:
        raise RuntimeError((done.stderr + done.stdout).decode().strip())
    return done.stdout


def sql(query):
    return json.loads(wrangler("d1", "execute", "DB", *WHERE, "--json", "--command", query))[0]["results"]


def quote(text):
    return "'" + text.replace("'", "''") + "'"


def build():
    """The page, tunes and sheet music as static files, which Cloudflare serves without limit."""
    public = WEB / "public"
    for folder in ("tune", "sheet"):
        (public / folder).mkdir(parents=True, exist_ok=True)
    (public / "index.html").write_bytes((collect.ROOT / "collect.html").read_bytes())
    (public / "_headers").write_text(HEADERS)
    titles = {name: tune["title"] for name, tune in collect.TUNES.items()}
    (public / "tunes").write_text(json.dumps({"consent": CONSENT, "invite": True, "tunes": titles,
                                                 "words": collect.WORDS}))
    for name, tune in collect.TUNES.items():
        (public / "tune" / name).write_bytes(collect.reference(tune))
        (public / "sheet" / name).write_text(collect.sheet(name))


def schema():
    wrangler("d1", "execute", "DB", *WHERE, "--yes", "--file", "schema.sql")


def deploy():
    build()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log"
        subprocess.run([*WRANGLER, "deploy"], cwd=WEB, check=True,
                       env={**os.environ, "WRANGLER_OUTPUT_FILE_PATH": str(log)})
        entries = [json.loads(line) for line in log.read_text().splitlines()]
    schema()
    url = next(e["targets"][0] for e in entries if e["type"] == "deploy")
    URL.write_text(url)
    print(f"Online at {url}. Make a link with: uv run web.py invite NAME")


def invite(name, takes=60):
    code = secrets.token_urlsafe(16)
    sql(f"INSERT INTO invites (code, name, max) VALUES ({quote(code)}, {quote(name)}, {int(takes)})")
    return code


def invites():
    return sql("SELECT name, max, (SELECT count(*) FROM takes WHERE invite = code) AS sent FROM invites ORDER BY name")


def revoke(name):
    return bool(sql(f"DELETE FROM invites WHERE name = {quote(name)} RETURNING name"))


def fetch(take):
    """A take's audio, or None. Wrangler reports a missing one as text, not as a failure."""
    try:
        wav = wrangler("kv", "key", "get", take, "--binding", "HUMS", *WHERE)
    except RuntimeError:
        return None
    return wav if wav.startswith(b"RIFF") else None


def pull():
    """Copy new takes, then remove any that were deleted on the page. Returns the ids copied."""
    rows = sql("SELECT * FROM takes WHERE copied = 0 AND deleted = 0 ORDER BY id")
    copied = []
    with ThreadPoolExecutor(4) as pool:
        for row, wav in zip(rows, pool.map(fetch, [row["id"] for row in rows])):
            if wav is None:
                print(f"{row['id']}: couldn't fetch it, will try again next time")
                continue
            sent = datetime.fromisoformat(row["sent"]).astimezone().replace(tzinfo=None)
            try:
                collect.save(wav, row["tune"], row["singer"], row["style"], row["id"], sent, CONSENT)
            except ValueError as e:
                print(f"{row['id']}: left on Cloudflare. {e}")
                continue
            copied.append(row["id"])
    if copied:
        ids = ", ".join(map(quote, copied))
        sql(f"UPDATE takes SET copied = 1, singer = '' WHERE id IN ({ids})")
        with tempfile.NamedTemporaryFile("w", suffix=".json") as keys:
            json.dump(copied, keys)
            keys.flush()
            wrangler("kv", "bulk", "delete", keys.name, "--force", "--binding", "HUMS", *WHERE)
    # After the update, so a take deleted while it was being copied goes too.
    for row in sql("SELECT id FROM takes WHERE deleted = 1"):
        collect.delete(row["id"])
    return copied


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("deploy", "invites", "pull"):
        commands.add_parser(command)
    new = commands.add_parser("invite")
    new.add_argument("name")
    new.add_argument("--takes", type=int, default=60)
    commands.add_parser("revoke").add_argument("name")
    args = parser.parse_args()
    try:
        match args.command:
            case "deploy":
                deploy()
            case "invite":
                if not URL.exists():
                    sys.exit("Put the page online first: uv run web.py deploy")
                print(f"{URL.read_text()}/#{invite(args.name, args.takes)}")
            case "invites":
                for row in invites():
                    print(f"{row['name']}: {row['sent']} of {row['max']} sent")
            case "revoke":
                print(f"{args.name}'s link is off." if revoke(args.name) else f"No link for {args.name}.")
            case "pull":
                print(f"Copied {len(pull())} takes into hums/.")
    except RuntimeError as e:
        sys.exit(str(e))
