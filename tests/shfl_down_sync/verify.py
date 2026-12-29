#!/usr/bin/env python3
"""Run python3 -IB tests/shfl_down_sync/verify.py with GNU C++17. No toolkit required.

Checks __shfl_down_sync against words worked out here, its refusals, and that seeded faults in it are noticed where
predicted. README.md says what this does and does not show.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
         "-fno-extern-tls-init", "-fdiagnostics-color=never"]
ON = "-DCUDA_EMU_SHFL_DOWN_SYNC"
TYPES, THREADS, SEEDS = ("int", "unsigned", "float"), 128, "123"
FROZEN = "917a83e86c1baf92c167cc89a84ae6b1673821b9459e71cff76a1196c24dc33a"
STOPS = {
    "part": "a down shuffle over part of a warp",
    "half": "a down shuffle over part of a warp",
    "width": "a down shuffle of another width than the warp",
    "far": "a down shuffle by more than 31 lanes",
    "far33": "a down shuffle by more than 31 lanes",
    "negative": "a down shuffle by more than 31 lanes",
    "disagree": "a down shuffle's lanes disagree on the offset",
    "absent": "a warp instruction this lane does not take part in",
    "mixed": "the lanes of a warp are at different instructions",
}
RULE = "l[i + o <= 31u ? i + o : i]->in[0]"
# {fault: (text of cuda_emu.h or cuda_emu.cpp, instead, the first wrong word as (type, delta, thread), or the refusal that is lost)}
FAULTS = {
    "past the end wraps": (RULE, "l[(i + o) & 31u]->in[0]", ("int", 1, 31)),
    "past the end gives 0": (RULE, "(i + o <= 31u ? l[i + o]->in[0] : 0u)", ("int", 1, 31)),
    "past the end takes lane 31": (RULE, "l[i + o <= 31u ? i + o : 31u]->in[0]", ("int", 2, 30)),
    "one lane short": (RULE, "l[i + o < 31u ? i + o : i]->in[0]", ("int", 1, 30)),
    "up instead of down": (RULE, "l[i >= o ? i - o : i]->in[0]", ("int", 1, 0)),
    "one lane too far": (RULE, "l[i + o < 31u ? i + o + 1u : i]->in[0]", ("int", 0, 0)),
    "converts the value": ("in[0] = words[k];", "in[0] = k ? words[k] : (uint32_t)(int64_t)v;", ("float", 0, 0)),
    "64 bits have one word": ("4u * k < sizeof(T); ++k) {\n    in[0] = words[k];", "k < 1u; ++k) {\n    in[0] = words[k];", {"wide"}),
    "no mask check": ('if (mask != 0xFFFFFFFFu) stop("a down shuffle over part of a warp");', "(void)mask;", {"half", "part"}),
    "no width check": ('if (width != 32) stop("a down shuffle of another width than the warp");', "(void)width;", {"width"}),
    "no offset check": ('if (o > 31u) stop("a down shuffle by more than 31 lanes");', "", {"far", "far33", "negative"}),
    "only rejects endpoints": ('if (o > 31u) stop("a down shuffle by more than 31 lanes");', 'if (o == 32u || o == 0xffffffffu) stop("a down shuffle by more than 31 lanes");', {"far33"}),
    "no agreement check": ('if (o != l[0]->in[1]) stop("a down shuffle\'s lanes disagree on the offset");', "", {"disagree"}),
}


def warps(values):
    return [values[i:i + 32] for i in range(0, len(values), 32)]


def down(warp, delta):
    """The PTX manual's shfl.sync.down with c = 31 as lists: the warp without its first lanes, then the lanes that had no source"""
    return warp[delta:] + warp[32 - delta:]


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def expected():
    integers = [(t + 1) * 0x9E3779B1 % 2 ** 32 for t in range(THREADS)]
    floats = [0x80000001 + t if t % 2 else 0x7F800001 + t for t in range(THREADS)]
    words = [w for values in (integers, integers, floats) for delta in range(32) for warp in warps(values) for w in down(warp, delta)]
    sums = [(w >> 8) / 2 ** (t % 20) for t, w in enumerate(integers)]
    plain = []
    for i, warp in enumerate(warps(sums)):
        total = 0.0
        for value in warp:
            total = fp32(total + value)
        plain.append(total)
        for delta in (16, 8, 4, 2, 1):
            warp = [fp32(a + b) for a, b in zip(warp, down(warp, delta))]  # binary64 holds more than twice 24 bits: rounded once
        sums[32 * i:32 * i + 32] = warp
    if not any(sums[32 * i] != total for i, total in enumerate(plain)):
        sys.exit("INVALID_CASE: the reduction does not depend on its order")
    return struct.pack(f"<{len(words)}I", *words) + struct.pack(f"<{THREADS}f", *sums)


def first_wrong(want, got):
    """(type or "reduction", delta, thread) of the first word that differs, or None"""
    if len(got) != len(want):
        return "size", len(got), len(want)
    word = next((i for i in range(0, len(want), 4) if want[i:i + 4] != got[i:i + 4]), None)
    if word is None:
        return None
    place = word // 4
    return (TYPES[place // (32 * THREADS)], place // THREADS % 32, place % THREADS) if place < 96 * THREADS else ("reduction", 0, place % THREADS)


def verify(folder):
    want, wrong = expected(), 0
    digest = hashlib.sha256(want).hexdigest()
    if digest != FROZEN:
        sys.exit(f"INVALID_CASE: the expected words have digest {digest}, not the frozen one")

    def report(right, text):
        nonlocal wrong
        wrong += not right
        print(f"{'as predicted' if right else 'CHANGED'}: {text}")

    def compiler(core):
        return ["g++", *FLAGS, f"-I{core}", f"-I{CORE}", f"-I{CORE / 'include'}"]

    def refuses(text, source, *switches):
        ran = subprocess.run([*compiler(CORE), *switches, "-fsyntax-only", source], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        return ran.returncode == 1 and text in ran.stderr

    def program(name, core=CORE):
        # A faulty core has its own cuda_emu.cpp, where the exchange is.
        objects = library if core == CORE else [library[0], core / "cuda_emu.cpp"]
        subprocess.run([*compiler(core), ON, HERE / "check.cpp", *objects, "-o", folder / name], check=True)
        return folder / name

    def run(name, *arguments):
        return subprocess.run([folder / name, *arguments], capture_output=True, timeout=60)

    def stops(name, mode):
        ran = run(name, mode)
        return ran.returncode == -6 and f"cuda_emu: {STOPS[mode]} (" in ran.stderr.decode()

    check, own = HERE / "check.cpp", folder / "own.cpp"
    own.write_text('#include "cuda_emu.h"\nfloat __shfl_down_sync(uint32_t, float v, int) { return v; }\n')
    for switches in ([], ["-DCUDA_EMU_SHFL_SYNC"]):
        report(refuses("'__shfl_down_sync' was not declared", check, *switches), f"no __shfl_down_sync with {switches or 'no switch'}")
        subprocess.run([*compiler(CORE), *switches, "-fsyntax-only", own], check=True)
    for name in ("short", "char", "bool", "uint2", "const char*"):
        report(refuses("__shfl_down_sync does not take this type", check, ON, f"-DREFUSED_TYPE={name}"), f"{name} does not compile")

    library = []
    for file in ("api.cpp", "cuda_emu.cpp"):
        library.append(folder / f"{file}.o")
        subprocess.run([*compiler(CORE), "-c", CORE / file, "-o", library[-1]], check=True)
    program("check")
    for seed in SEEDS:
        ran = run("check", "values", seed)
        report(ran.returncode == 0 and ran.stdout == want, f"seed {seed}: {len(want) // 4} words, first wrong: {first_wrong(want, ran.stdout)}")
    for mode, text in STOPS.items():
        report(stops("check", mode), f"{mode} stops: {text}")
    report(run("check", "wide").returncode == 0, "the types of 64 bits move as their two words")

    texts = {file: (CORE / file).read_text() for file in ("cuda_emu.h", "cuda_emu.cpp")}
    for i, (name, (old, new, place)) in enumerate(FAULTS.items()):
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
        found = first_wrong(want, ran.stdout) if ran.returncode == 0 else f"exit {ran.returncode}"
        lost = [mode for mode in STOPS if not stops(f"fault{i}", mode)] + ["wide"] * (run(f"fault{i}", "wide").returncode != 0)
        # A fault that moves wrong words moves those of 64 bits wrong too.
        right = (found == place and lost == ["wide"]) if isinstance(place, tuple) else (found is None and set(lost) == place)
        report(right, f"fault '{name}': first wrong word {found}, refusals lost {lost}")
    print("DOWN SHUFFLE CHANGED" if wrong else f"DOWN SHUFFLE MATCHES; {len(STOPS)} refusals, {len(FAULTS)} faults noticed")
    return 1 if wrong else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        sys.exit(verify(Path(work)))
