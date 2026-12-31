"""Replay a GB10's ynf where the order gets so large that the answer is -infinity, and where a float has no longer each order, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/yn_large_order/check.py [PREFIX]

It builds check.cpp as Release (-O3) for all orders and as Debug (-O0) for those below 2^24, each with subnormals kept and as with -ftz=true, and as controls Release with a copy of the header that has a fault. Each
control has to be refused for exactly the answers that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": (["-O0", "-g"], 1 << 24), "Release": (["-O3", "-DNDEBUG"], 2**31 - 1)}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROWS = [(int(n), int(x, 16), int(y, 16)) for n, x, y in map(str.split, (HERE / "points.txt").read_text().splitlines())]
INFINITE = 0xFF800000
FIRST = {x: min(n for n, at, y in ROWS if at == x and y == INFINITE) for _, x, y in ROWS if y == INFINITE}  # the first order with -infinity
STEP = "const float next = fma(mul(t, float(k)), at, neg(before));"
END = "return at != at ? -kInf : at;"
# name: the text in the header, the one in its place, and the rows that change
CONTROLS = {"the order counted in FP32": (STEP, STEP.replace("float(k)", "(k <= 1 << 24 ? float(k) : 0x1p24f)"), [r for r in ROWS if r[0] > (1 << 24) + 2 and not r[1] >> 31]),
            "NaN behind the first -infinity": (END, "return at;", [r for r in ROWS if r[2] == INFINITE and r[0] >= FIRST[r[1]] + 2]),
            "the first -infinity one order late": (END, "return at != at ? -kInf : at == -kInf && before != -kInf ? -0x1.fffffep127f : at;", [r for r in ROWS if FIRST.get(r[1]) == r[0]])}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    options, most = BUILDS[build]
    due = 0
    if control:
        text, (old, new, rows) = (emu / "device_math.h").read_text(), CONTROLS[control]
        at = text.index(" static float yn(int n, float x) {")
        if text.count(old, at) != 1: return f"{control}: its place is not once in the header, so the control has to be written anew", 1
        (out / "device_math.h").write_text(text[:at] + text[at:].replace(old, new))
        due = 3 * len(rows)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *options, *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    r = subprocess.run([out / "check", HERE / "points.txt", str(most)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=200)
    refused, total, turned = (int(r.stdout.split()[k]) for k in (0, 2, 4))
    good = total == 3 * sum(n <= most for n, _, _ in ROWS) and refused == due and (control or turned == total)
    return f"{build} {mode}, {control or 'the header'}: {r.stdout.strip()}{'' if good else f', NOT as due ({due})'}", not good


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ROWS) == 22 and len(FIRST) == 4 and all(rows for _, _, rows in CONTROLS.values())
    jobs = [("Release", "keep", control) for control in CONTROLS] + [(b, m, None) for b in BUILDS for m in MODES]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*job, emu, work) for job in jobs]))
    for line, _ in done: print(line)
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
