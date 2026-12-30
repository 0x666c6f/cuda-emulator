"""Replay a GB10's sincospif, sinpif and cospif at whole, half and quarter numbers, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/sincospif_halves/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy whose sincospi gives its two
results in the wrong order or with a wrong sign. Each control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an
installed package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
BODY = "{ *s = sinpi(x); *c = cospi(x); }"
MINUS = 0x80000000


def number(w): return struct.unpack("<f", struct.pack("<I", w))[0]


def is_half(w): return w & ~MINUS < 0x7F800000 and number(w) % 1 == 0.5


def is_odd(w): return w & ~MINUS < 0x7F800000 and number(w) % 2 == 1


# name: what the copy does behind the right answers, and the two words that it gives, of x and the right ones
FAULTS = {"the two results swapped": ("const float t = *s; *s = *c; *c = t;", lambda x, s, c: (c, s)),
          "swapped at half numbers alone": ("if (x - whole(x) == 0.5f || x - whole(x) == -0.5f) { const float t = *s; *s = *c; *c = t; }", lambda x, s, c: (c, s) if is_half(x) else (s, c)),
          "the other zero as the sine of odd numbers": ("if (*c == -1.0f && *s == 0.0f) *s = -*s;", lambda x, s, c: (s ^ MINUS, c) if is_odd(x) else (s, c)),
          "+0 for every zero of the sine": ("if (*s == 0.0f) *s = 0.0f;", lambda x, s, c: (s & ~MINUS if s == MINUS else s, c)),
          "-0 for every zero of the cosine": ("if (*c == 0.0f) *c = -0.0f;", lambda x, s, c: (s, MINUS if c == 0 else c)),
          "the sine without the sign of x at half numbers": ("if (*c == 0.0f) *s = abs(*s);", lambda x, s, c: (s & ~MINUS, c) if is_half(x) else (s, c))}


def table():
    rows = [[int(word, 16) for word in line.split()] for line in (HERE / "points.txt").read_text().splitlines()]
    return {"keep": [(x, s, c) for x, s, c, _, _ in rows], "ftz": [(x, s, c) for x, _, _, s, c in rows]}


def due(fault, rows):
    """So many answers of sincospif and sincospi are other ones."""
    return 2 * sum((s != t) + (c != d) for x, s, c in rows for t, d in [FAULTS[fault][1](x, s, c)])


def replay(job):
    build, mode, fault, emu, work, rows = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(BODY) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(BODY, f"{BODY[:-1]}{FAULTS[fault][0]} }}"))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 8 * len(rows) and refused == (total if wrong else due(fault, rows) if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    assert all(due(fault, rows[mode]) for fault in FAULTS for mode in MODES)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, rows[m]) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
