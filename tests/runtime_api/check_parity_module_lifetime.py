"""Compare CUDA module lifetime with the unchanged GB10 probe."""

import difflib
import subprocess
import sys
from pathlib import Path


def main(binary, golden_path):
    golden = Path(golden_path).read_bytes()
    actual = subprocess.check_output([binary])
    if actual != golden:
        sys.stderr.writelines(difflib.unified_diff(
            golden.decode().splitlines(keepends=True), actual.decode().splitlines(keepends=True),
            fromfile="GB10", tofile="emulator",
        ))
        return 1

    # A stale module used to return the same metadata as a live module.
    stale = next(row for row in golden.splitlines() if row.startswith(b"owner_destroyed "))
    live = next(row for row in golden.splitlines() if row.startswith(b"owner "))
    assert actual != golden.replace(stale, live.replace(b"owner ", b"owner_destroyed ", 1))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
