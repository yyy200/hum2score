"""Print the note-name match % per melody for both engines."""
import tempfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

from melodies import MELODIES, heard, names, synth


def match(want, got):
    """Notes in the right order, as a share of the longer list, so extra notes cost too."""
    same = sum(b.size for b in SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
    return 100 * same / max(len(want), len(got))


def check(tmp, name, engine):
    want = names(MELODIES[name])
    try:
        got = heard(Path(tmp) / f"{name}.wav", engine)
    except Exception as e:
        return f"{name:16}{engine:13}error  {str(e).strip().splitlines()[-1]}"
    pct = match(want, got)
    return f"{name:16}{engine:13}{pct:4.0f}%" + ("" if pct == 100 else f"  got: {' '.join(got)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        for name, melody in MELODIES.items():
            synth(Path(tmp) / f"{name}.wav", melody)
        # basic-pitch runs as subprocesses, so it can go in parallel; pyin runs one at a time.
        slow = {name: pool.submit(check, tmp, name, "basic-pitch") for name in MELODIES}
        for name in MELODIES:
            print(check(tmp, name, "pyin"))
            print(slow[name].result())
