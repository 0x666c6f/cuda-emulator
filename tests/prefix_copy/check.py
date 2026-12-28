"""Check the prefix and suffix copies of launch.cpp against byte ranges written down by hand."""

import subprocess
import sys
from pathlib import Path

# The sequence is the 160 bytes 0, 1, ... 159: token i is bytes 4i to 4i+3, and no byte value occurs twice.
# FILL is no byte of the sequence, so a byte that was never written cannot pass for a copied one.
SEQUENCE = bytes(range(160))
FILL = 0xEE
SLOT = 160
GUARD = bytes([FILL]) * 64

# split: bytes of the prefix, bytes of the suffix, bytes of the suffix when it is read one token too early
CASES = {
    1: (range(0, 4), range(4, 160), range(0, 156)),
    17: (range(0, 68), range(68, 160), range(64, 156)),
    39: (range(0, 156), range(156, 160), range(152, 156)),
}


def arena(prefix, suffix):
    """Guard, sequence, guard, prefix slot, guard, suffix slot, guard: 736 bytes, whatever the split."""
    slots = (SEQUENCE, bytes(prefix), bytes(suffix))
    return GUARD + b"".join(slot.ljust(SLOT, bytes([FILL])) + GUARD for slot in slots)


def launch(binary, split, mode):
    before = arena(b"", b"")
    return subprocess.run([binary, str(split), mode], input=before, stdout=subprocess.PIPE, check=True).stdout


def require(label, got, want):
    if got != want:
        shared = min(len(got), len(want))
        first = next((i for i in range(shared) if got[i] != want[i]), shared)
        raise SystemExit(f"{label}: FAIL, first difference at byte {first}; lengths {len(got)} and {len(want)}")


def main(binary):
    for split, (prefix, suffix, early) in CASES.items():
        want, bad = arena(prefix, suffix), arena(prefix, early)
        require(f"split {split} clean", launch(binary, split, "clean"), want)
        print(f"split {split} clean: MATCH, {len(want)} bytes")

        # The fault has to give exactly the predicted arena, and that arena has to differ from the right one.
        require(f"split {split} early", launch(binary, split, "early"), bad)
        at = [i for i in range(len(want)) if want[i] != bad[i]]
        if at != list(range(512, 512 + len(suffix))):
            raise SystemExit(f"split {split} early: FAIL, the prediction does not cover the suffix")
        print(f"split {split} early: REJECTED, {len(at)} bytes differ, first at {at[0]}")
    print("prefix_copy: 3 clean launches matched, 3 faults rejected as predicted")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 check.py LAUNCH_BINARY")
    main(str(Path(sys.argv[1]).resolve(strict=True)))
