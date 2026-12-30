"""Two runs of one fixture at the same time, in the order in which files with a fixed name collide: both write, one reads and removes, then the other reads."""

import os
import subprocess
import tempfile
from pathlib import Path


def outputs(binary, tmp, *shared):
    runs = [subprocess.Popen([binary, "wait", *shared], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env={**os.environ, "TMPDIR": str(tmp)}) for _ in range(2)]
    try:
        assert [r.stderr.read(1) for r in runs] == [b".", b"."], "a run did not get as far as its files"
        folders = [p for p in Path(tmp).iterdir() if any(p.iterdir())]
        out = [r.communicate(b".", timeout=25)[0] for r in runs]  # the first one ends before the second one goes on
        return [(r.returncode, o) for r, o in zip(runs, out)], len(folders)
    finally:
        for r in runs:
            r.kill()
            r.wait()


def check(binary, golden):
    with tempfile.TemporaryDirectory() as tmp:
        got, folders = outputs(binary, tmp)
        assert got == [(0, golden)] * 2, f"two runs at the same time disturb each other: {got}"
        assert folders == 2 and not os.listdir(tmp), "each run needs a folder of its own and has to remove it"
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp, "shared")
        shared.mkdir()
        got, _ = outputs(binary, tmp, str(shared))
        assert got[0] == (0, golden) and got[1][1] != golden, "negative control not detected: two runs with the same files"
