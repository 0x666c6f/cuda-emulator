#!/usr/bin/env python3
"""Run python3 -IB tests/shfl_up_sync/verify.py with GNU C++17. No toolkit required.

Checks __shfl_up_sync against words worked out here, its refusals, and that seeded faults in it are noticed where
predicted. README.md says what this does and does not show.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
         "-fno-extern-tls-init", "-fdiagnostics-color=never"]
THREADS, SEEDS = 128, "123"
FAR = [*range(32, 96), -1, -31, -32, -2 ** 31, 2 ** 31 - 1, 256, 65537, 2 ** 30]
LEGAL_WORDS = 97 * THREADS  # offsets 0 to 31 and the running sum, which come first
FROZEN = ("bfb7a87ba473dd5f1e8264b08fbb3cb48459d36dee9aa813d06affaf8d6ca8bf",  # these
          "961af01b0eb676e03f9ac37b9a5e1b803e06c31036ca4b2a51655b58c1c60880")  # the offsets of FAR
STOPS = {
    "part": "a shuffle over part of a warp",
    "half": "a shuffle over part of a warp",
    "disagree": "a shuffle's lanes disagree on the offset",
    "disagree far": "a shuffle's lanes disagree on the offset",
    "absent": "a warp instruction this lane does not take part in",
    "mixed": "the lanes of a warp are at different instructions",
    "xor": "a shuffle reads past the warp",
}
RULE = "(i >= o ? i - o : i)"
LOW = "in[1] = KIND == 1 ? o & 31u : o;"
AGREE = 'if (o != l[0]->in[1]) stop("a shuffle\'s lanes disagree on the offset");'
VALUE = "memcpy(in, &v, 4);\n  " + LOW
# {fault: (text of cuda_emu.h or cuda_emu.cpp, instead, first wrong word as (type, offset, thread), refusals lost, what "own" does)}
FAULTS = {
    "before the start wraps": (RULE, "((i - o) & 31u)", ("int", 1, 0), [], "wrong"),
    "before the start takes lane 0": (RULE, "(i >= o ? i - o : 0u)", ("int", 2, 1), [], "right"),
    "one lane short": (RULE, "(i > o ? i - o : i)", ("int", 1, 1), [], "wrong"),
    "one lane too far": (RULE, "(i > o ? i - o - 1u : i)", ("int", 0, 1), [], "wrong"),
    "down instead of up": (RULE, "(i + o <= 31u ? i + o : i)", ("int", 1, 0), [], "wrong"),
    "xor instead of up": ("KIND == 0 ? i ^ o", "KIND <= 1 ? i ^ o", ("int", 1, 0), [], "wrong"),
    "converts the value": (VALUE, "in[0] = (uint32_t)(int64_t)v;\n  " + LOW, ("float", 0, 0), [], "right"),
    "the whole offset": (LOW, "in[1] = o;", ("int", 33, 1), [], "stops"),
    "six bits of the offset": (LOW, "in[1] = KIND == 1 ? o & 63u : o;", ("int", 33, 1), [], "stops"),
    "four bits of the offset": (LOW, "in[1] = KIND == 1 ? o & 15u : o;", ("int", 16, 16), [], "right"),
    "no more than 31": (LOW, "in[1] = KIND == 1 && o > 31u ? 31u : o;", ("int", 32, 31), ["disagree far"], "stops"),
    "xor takes five bits too": (LOW, "in[1] = o & 31u;", None, ["xor"], "right"),
    "no mask check": ('if (mask != 0xFFFFFFFFu) stop("a shuffle over part of a warp");\n  uint32_t in[2];\n  ' + VALUE,
                      "(void)mask;\n  uint32_t in[2];\n  " + VALUE, None, ["part", "half"], "right"),
    "no agreement check": (AGREE, "", None, ["disagree", "disagree far"], "right"),
}


def warps(values):
    return [values[i:i + 32] for i in range(0, len(values), 32)]


def up(warp, offset):
    """The PTX manual's shfl.sync.up with c = 0 as lists: the lanes that had no source, then the warp without its last lanes"""
    low = offset % 32  # bval[4:0] = b[4:0]
    return warp[:low] + warp[:32 - low]


def words():
    return [(t + 1) * 0x9E3779B1 % 2 ** 32 for t in range(THREADS)]


def expected():
    """[((type or "sum", offset, thread), word)] in the order in which check.cpp writes them"""
    values = {"int": words(), "unsigned": words(), "float": [0x80000001 + t if t % 2 else 0x7F800001 + t for t in range(THREADS)]}

    def moved(offsets):
        return [((name, offset, t), word) for name, sent in values.items() for offset in offsets
                for t, word in enumerate(word for warp in warps(sent) for word in up(warp, offset))]

    sums = [s % 2 ** 32 for warp in warps(words()) for s in accumulate(warp)]
    return [*moved(range(32)), *((("sum", 0, t), s) for t, s in enumerate(sums)), *moved(FAR)]


def first_wrong(want, got):
    """The place of the first word that differs, or None"""
    if len(got) != 4 * len(want):
        return "size", 4 * len(want), len(got)
    return next((place for (place, word), (other,) in zip(want, struct.iter_unpack("<I", got)) if word != other), None)


def verify(folder):
    want, wrong = expected(), 0
    raw = struct.pack(f"<{len(want)}I", *(word for _, word in want))
    digests = tuple(hashlib.sha256(part).hexdigest() for part in (raw[:4 * LEGAL_WORDS], raw[4 * LEGAL_WORDS:]))
    if digests != FROZEN:
        sys.exit(f"INVALID_CASE: the expected words have digests {digests}, not the frozen ones")

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}")

    def compiler(core):
        return ["g++", *FLAGS, f"-I{core}", f"-I{CORE}", f"-I{CORE / 'include'}"]

    def program(name, core=CORE):
        # A faulty core has its own cuda_emu.cpp, where the exchange is.
        objects = library if core == CORE else [library[0], core / "cuda_emu.cpp"]
        subprocess.run([*compiler(core), HERE / "check.cpp", *objects, "-o", folder / name], check=True)

    def run(name, *arguments):
        return subprocess.run([folder / name, *arguments], capture_output=True, timeout=60)

    def stopped(ran, text):
        return ran.returncode == -6 and f"cuda_emu: {text} (" in ran.stderr.decode()

    def own(name):
        ran = run(name, "own")
        if stopped(ran, STOPS["disagree"]):
            return "stops"
        return "right" if ran.returncode == 0 and ran.stdout == struct.pack("<32I", *up(words()[:32], 1)) else "wrong"

    library = []
    for file in ("api.cpp", "cuda_emu.cpp"):
        library.append(folder / f"{file}.o")
        subprocess.run([*compiler(CORE), "-c", CORE / file, "-o", library[-1]], check=True)
    program("check")

    for name in ("double", "long long", "short", "uint2"):
        ran = subprocess.run([*compiler(CORE), f"-DREFUSED_TYPE={name}", "-fsyntax-only", HERE / "check.cpp"], capture_output=True, text=True)
        report(ran.returncode == 1 and "32-bit shuffles" in ran.stderr, f"{name} does not compile")
    for seed in SEEDS:
        ran = run("check", "values", seed)
        legal = ran.stdout[:4 * LEGAL_WORDS] == raw[:4 * LEGAL_WORDS]
        report(ran.returncode == 0 and legal, f"seed {seed}: {LEGAL_WORDS} words of offsets 0 to 31")
        report(ran.returncode == 0 and ran.stdout == raw, f"seed {seed}: {len(want)} words with the high offsets, first wrong: {first_wrong(want, ran.stdout)}")
    found = own("check")
    report(found == "right", f"offsets 1, 33, 65, ... in one warp: {found}")
    for mode, text in STOPS.items():
        report(stopped(run("check", mode), text), f"{mode} stops: {text}")
    if wrong:
        print("UP SHUFFLE CHANGED; no faults tried")
        return 1

    texts = {file: (CORE / file).read_text() for file in ("cuda_emu.h", "cuda_emu.cpp")}
    for i, (name, (old, new, *predicted)) in enumerate(FAULTS.items()):
        found = sum(text.count(old) for text in texts.values())
        if found != 1:
            sys.exit(f"INVALID_CASE: '{old}' is in cuda_emu.h and cuda_emu.cpp {found} times")
        core = folder / f"fault{i}.core"
        core.mkdir()
        # All headers of the core: an #include "..." looks next to its own file first.
        for file in CORE.glob("*.h"):
            (core / file.name).write_text(file.read_text())
        for file, text in texts.items():
            (core / file).write_text(text.replace(old, new))
        program(f"fault{i}", core)
        ran = run(f"fault{i}", "values", SEEDS[0])
        place = first_wrong(want, ran.stdout) if ran.returncode == 0 else f"exit {ran.returncode}"
        lost = [mode for mode, text in STOPS.items() if not stopped(run(f"fault{i}", mode), text)]
        result = [place, lost, own(f"fault{i}")]
        report(result == predicted, f"fault '{name}': first wrong word {place}, refusals lost {lost}, offsets 1, 33, 65, ... {result[2]}")
    print("UP SHUFFLE CHANGED" if wrong else f"UP SHUFFLE MATCHES; {len(STOPS)} refusals, {len(FAULTS)} faults noticed")
    return 1 if wrong else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        sys.exit(verify(Path(work)))
