"""Compare VMM remap/access, MemPool location/export-import, and 2D/3D pitched memcpy/memset with GB10."""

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

    controls = [
        (b"swap=11223344,aabbccdd", b"swap=aabbccdd,aabbccdd"),
        (b"alias=cafebabe", b"alias=0"),
        (b"memset_err mis16=1 mis32=1 oob16=1 odd32=1", b"memset_err mis16=0 mis32=0 oob16=0 odd32=0"),
        (b"hash_a=f506c8e1170625d7", b"hash_a=0000000000000000"),
        (b"hash_b=3dfa277ce9a379ae", b"hash_b=0000000000000000"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected token missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
