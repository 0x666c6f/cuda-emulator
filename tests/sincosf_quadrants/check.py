"""Replay a GB10's __sincosf beside multiples of pi/2, both results, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/sincosf_quadrants/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the headers as they are, and as controls with copies that swap the
results or take another quarter. The controls have to be refused, all but one for exactly the answers that they change, as the table itself tells. PREFIX is the include directory of
an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
HEADERS = ("fast_math.h", "approx_unit.h")
PAIR = "*sptr = __sinf(x); *cptr = __cosf(x)"
TURNS = "const uint32_t r = uint32_t(p >> (23 + high));"
MINUS, HALF_PI = 0x80000000, 0x3FC90FDB
swapped = lambda x, s, c: (c, s)
after = lambda x, s, c: (c, s ^ MINUS)
before = lambda x, s, c: (c ^ MINUS, s)
beside = lambda x: x & ~MINUS in (HALF_PI - 1, HALF_PI)
AT = "const bool at = (w(x) & 0x7FFFFFFFu) - 0x3FC90FDAu < 2u; "
# name: the text of a header, the text in its place, and what the pair of answers for x becomes; None where the table does not tell
FAULTS = {"results swapped": (PAIR, "*sptr = __cosf(x); *cptr = __sinf(x)", swapped),
          "results swapped beside pi/2 alone": (PAIR, AT + "*sptr = at ? __cosf(x) : __sinf(x); *cptr = at ? __sinf(x) : __cosf(x)", lambda x, s, c: swapped(x, s, c) if beside(x) else (s, c)),
          "the next quarter": (PAIR, "*sptr = __cosf(x); *cptr = f(w(__sinf(x)) ^ 0x80000000u)", after),
          "the quarter before, beside pi/2 alone": (PAIR, AT + "*sptr = at ? f(w(__cosf(x)) ^ 0x80000000u) : __sinf(x); *cptr = at ? __sinf(x) : __cosf(x)", lambda x, s, c: before(x, s, c) if beside(x) else (s, c)),
          "the quarter after pi/2 one number early": (PAIR, "*sptr = __sinf(x); *cptr = f(w(__cosf(x)) ^ ((w(x) & 0x7FFFFFFFu) == 0x3FC90FDBu ? 0x80000000u : 0u))", lambda x, s, c: (s, c ^ MINUS) if x & ~MINUS == HALF_PI else (s, c)),
          "the turn rounded up in the place of cut": (TURNS, "const uint32_t r = uint32_t((p + (1ull << (23 + high)) - 1) >> (23 + high));", None)}


def table(): return [[int(v, 16) for v in line.split()] for line in (HERE / "numbers.txt").read_text().splitlines()]


def replay(job):
    build, mode, fault, emu, work, due, total = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        old, new, _ = FAULTS[fault]
        texts = {name: (emu / name).read_text() for name in HEADERS}
        if sum(text.count(old) for text in texts.values()) != 1: return [f"{fault}: its place is not once in the headers, so the control has to be written anew"], 1
        for name, text in texts.items(): (out / name).write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, asked, _ = r.stdout.split()
        refused, asked = int(refused), int(asked)
        want = asked if wrong else due[fault] if fault else 0
        good = refused == want if want is not None else 0 < refused < asked
        lines.append(f"{build} {mode}, {fault or ('words made wrong' if wrong else 'the headers')}: {refused} of {asked} answers refused{'' if good else ', NOT as due'}")
        bad += not good or asked != total
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    rows = table()
    due = {name: changes and sum(a != b for x, s, c in rows for a, b in zip((s, c), changes(x, s, c))) for name, (_, _, changes) in FAULTS.items()}
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work, due, 2 * len(rows)) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
