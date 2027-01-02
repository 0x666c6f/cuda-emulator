"""Replay a GB10's powf for odd, even and other powers of zeros, infinities and negative numbers, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/pow_parity/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy that takes other numbers for
odd. Each control has to be refused for exactly the pairs that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this
tree's emu/."""
import os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "const bool odd = eq(abs(sub(y, add(half, half))), 1.0f);"
RULE = LINE[len("const bool odd = "):-1]
whole = lambda b: b != float("inf") and b == int(b)
odd = lambda b: whole(b) and int(b) % 2 == 1
# name: what stands for odd in the header, and the same for the size of y here
FAULTS = {"no power as odd": (RULE.replace("1.0f", "3.0f"), lambda b: False),
          "each whole power as odd": ("eq(half, half) && eq(whole(y), y) && !eq(b, kInf)", whole),
          "a power with a fraction by its whole part": (RULE.replace("sub(y, ", "sub(whole(y), "), lambda b: b != float("inf") and int(b) % 2 == 1),
          "odd powers up to 65535 alone": (RULE + " && b < 65536.0f", lambda b: odd(b) and b < 2 ** 16),
          "odd powers below 2^23 alone": (RULE + " && b < 0x1p23f", lambda b: odd(b) and b < 2 ** 23),
          "2^24 - 1 as even": (RULE + " && b != 16777215.0f", lambda b: odd(b) and b != 2 ** 24 - 1),
          "2^24 as odd": (RULE + " || b == 0x1p24f", lambda b: odd(b) or b == 2 ** 24)}


def value(w): return struct.unpack("<f", struct.pack("<I", w))[0]
def table(): return [[int(v, 16) for v in line.split()[:4]] for line in (HERE / "pairs.txt").read_text().splitlines()]


def changed(x, y, right, rule):
    """The sign of an answer is that of x if y is odd. NaNs, and 1 for y = 0 and for an infinite power of -1, come before."""
    b = abs(value(y))
    return x >> 31 and right & 0x7FFFFFFF <= 0x7F800000 and 0 < b and not (x == 0xBF800000 and b == float("inf")) and rule(b) != odd(b)


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LINE, f"const bool odd = {FAULTS[fault][0]};"))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        good = asked == total and refused == (asked if wrong else due[fault, mode] if fault else 0)
        lines.append(f"{build} {mode}, {fault or ('signs made wrong' if wrong else 'the header')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {(name, m): 3 * sum(bool(changed(x, y, (keep, ftz)[m == "ftz"], rule)) for x, y, keep, ftz in rows) for name, (_, rule) in FAULTS.items() for m in MODES}  # by three names
    assert all(due.values())
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 3 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
