"""Replay a GB10's log2f at powers of two and their neighbors, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/log2_edges/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that gives a wrong
exponent or flushes in another way. The controls have to be refused for exactly the inputs that they change, as the table itself tells. PREFIX is the include directory of an installed
package, in the place of this tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  static float log2(float x) {\n"
LEAST, POWER, ONE = 0x00800000, 0x00400000, 0x3F800000
low = lambda w: 0 < w < LEAST
beside = lambda w: 0 < w < 0x7F800000 and any(p & (p - 1) == 0 if p < LEAST else p % LEAST == 0 for p in (w - 1, w + 1) if p)
whole = lambda w: value(w).is_integer()
# name: what the function gives, with r as the right answer, and which answers it changes: the word of x, the word with subnormals kept, the right word in this mode
FAULTS = {"-126 for 2^-127": ("x == 0x1p-127f && r == -127.0f ? -126.0f : r", lambda x, kept, right: x == POWER and right == kept),
          "an exponent one too large for each subnormal number": ("x < 0x1p-126f && r > -200.0f ? r + 1.0f : r", lambda x, kept, right: low(x) and right == kept),
          "-127 for 2^-126": ("x == 0x1p-126f ? -127.0f : r", lambda x, kept, right: x == LEAST),
          "subnormal numbers as 0": ("Device<true>::right_log2(x)", lambda x, kept, right: right == kept and x & 0x7FFFFFFF < LEAST and x & 0x7FFFFFFF),
          "subnormal numbers with -ftz=true too": ("Device<false>::right_log2(x)", lambda x, kept, right: kept != right),
          "a whole number beside each power of two": ("beside(x) ? ::rint(r) : r", lambda x, kept, right: beside(x) and right != 0xFF800000 and not whole(right)),
          "0 for the 40 numbers on each side of 1": ("code(x) - (0x3F800000u - 40u) <= 80u ? 0.0f : r", lambda x, kept, right: 0 < abs(x - ONE) <= 40)}
BESIDE = "  static bool beside(float x) { const uint32_t w = code(x); for (const uint32_t p : {w - 1u, w + 1u}) if (p && (p < 0x00800000u ? !(p & (p - 1u)) : !(p & 0x007FFFFFu))) return w && w < 0x7F800000u; return false; }\n"
# The next binade has to begin at the word 3F3504F3, sqrt(1/2) rounded down: one word later one input of the table has another answer, sqrt(2)
SPLIT, LATER = "parts(x, 0x3F3504F3u)", "parts(x, 0x3F3504F4u)"
LATE = "the next binade one word later"


def value(w): return struct.unpack("<f", struct.pack("<I", w))[0]
def table(): return [[int(v, 16) for v in line.split()[:3]] for line in (HERE / "numbers.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{[*FAULTS, LATE].index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1 or text.count(SPLIT) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        text = text.replace(SPLIT, LATER) if fault == LATE else text.replace(LINE, f"{BESIDE}  static float log2(float x) {{ [[maybe_unused]] const float r = right_log2(x); return {FAULTS[fault][0]}; }}\n" + LINE.replace("log2", "right_log2"))
        (out / "device_math.h").write_text(text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = refused == (asked if wrong else due[fault, mode] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {(name, m): 3 * sum(bool(changes(x, kept, (kept, ftz)[m == "ftz"])) for x, kept, ftz in rows) for name, (_, changes) in FAULTS.items() for m in MODES}  # by three names
    due |= {(LATE, m): 3 for m in MODES}
    # Some controls change nothing in one mode
    runs = [(b, m, fault) for b in BUILDS for m in MODES for fault in (None, *FAULTS, LATE) if fault is None or due[fault, m]]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*run, emu, work, due, 3 * len(rows)) for run in runs]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
