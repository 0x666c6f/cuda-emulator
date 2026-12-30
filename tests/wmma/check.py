"""CUDA's warp matrix functions in the emulator against a GB10. check.py PROGRAM PART

device   the digests in gb10.txt: all overloads, layouts and strides, with the registers of every fragment
stops    what must stop, with its words

check.py PROGRAM digests CAPTURE writes the lines of gb10.txt. check.py PROGRAM compare CAPTURE SEED says where a capture differs."""
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(program, *part):
    return subprocess.run([program, *part], stdout=subprocess.PIPE, check=True).stdout


def results(program, words):
    """(name, bytes) of each result."""
    at = 0
    for line in run(program, "names").decode().splitlines():
        size, name = line.split(" ", 1)
        yield name, words[at:at + int(size)]
        at += int(size)
    assert at == len(words), (at, len(words))


def digests(program, words):
    return [f"{hashlib.sha256(part).hexdigest()[:16]} {name}" for name, part in results(program, words)]


def device(program):
    want = [line for line in (HERE / "gb10.txt").read_text().splitlines() if line and line[0] != "#"]
    words = run(program, "run")
    have = digests(program, words)
    assert len(want) == len(have)
    wrong = [f"{b}: a GB10 has {a.split()[0]}" for a, b in zip(want, have) if a != b]
    print("\n".join(wrong + [f"{len(want)} digests, {len(words)} bytes, {len(wrong)} digests differ"]))
    assert not wrong


def compare(program, capture, seed):
    other, count = Path(capture).read_bytes(), 0
    for (name, a), (_, b) in zip(results(program, run(program, "run", seed)), results(program, other)):
        if a != b:
            wrong = [i for i in range(0, len(a), 4) if a[i:i + 4] != b[i:i + 4]]
            count += len(wrong)
            print(f"{name}: {len(wrong)} words differ, first at byte {wrong[0]}: {a[wrong[0]:wrong[0] + 4][::-1].hex()}, a GB10 has {b[wrong[0]:wrong[0] + 4][::-1].hex()}")
    print(f"{len(other) // 4} words, {count} differ")


ADDRESS, STRIDE, OTHER = ("load_matrix_sync and store_matrix_sync need an address on 32 bytes", "load_matrix_sync and store_matrix_sync need a stride in steps of 16 bytes",
                          "load_matrix_sync or store_matrix_sync: the lanes of a warp have different addresses or strides")
OUTSIDE, ABSENT, MIXED = "a warp instruction outside a running lane", "a warp instruction this lane does not take part in", "the lanes of a warp are at different instructions"
STOPS = {"host": OUTSIDE, "host_product": OUTSIDE, "null": ADDRESS, "address": ADDRESS, "stride": STRIDE, "short": "store_matrix_sync: a stride shorter than a line", "other_address": OTHER,
         "other_stride": OTHER, "other_layout": MIXED, "other_saturation": MIXED, "absent": ABSENT, "absent_load": ABSENT}


def stops(program):
    for part, words in STOPS.items():
        done = subprocess.run([program, "stop", part], stderr=subprocess.PIPE, text=True)
        assert done.returncode == -6 and f"cuda_emu: {words} (" in done.stderr, f"{part}: {done.returncode} {done.stderr}"
    assert subprocess.run([program, "stop", "none"]).returncode == 0
    print(f"{len(STOPS)} calls stopped, each with its words")


if __name__ == "__main__":
    program, part = sys.argv[1:3]
    if part == "digests":
        print("\n".join(digests(program, Path(sys.argv[3]).read_bytes())))
    elif part == "compare":
        compare(program, *sys.argv[3:5])
    else:
        {"device": device, "stops": stops}[part](program)
