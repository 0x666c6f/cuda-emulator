"""Replay a GB10's asinhf for small numbers, where the answer is the number itself or the one before it, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/asinh_itself/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which each stretch of one kind
of answer ends one input later or earlier, or which rounds the exact value once. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is
the include directory of an installed package, in the place of this tree's emu/."""
import decimal, os, pathlib, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LINE = "  static float asinh(float x) {\n"
ANSWERS = {int(x, 16): int(answer, 16) for x, answer in map(str.split, (HERE / "points.txt").read_text().splitlines())}
SELF = {x: answer == x for x, answer in ANSWERS.items()}  # or it is the number before x


def exact(x):
    """asinh x rounded once, for a small x."""
    with decimal.localcontext(decimal.Context(prec=60)):
        v = decimal.Decimal(struct.unpack("<f", struct.pack("<I", x & 0x7FFFFFFF))[0])
        v = v - v**3 / 6 + 3 * v**5 / 40 - 15 * v**7 / 336
        return x & 0xFF800000 | int((v / decimal.Decimal(2) ** ((x >> 23 & 255) - 150)).to_integral_value(decimal.ROUND_HALF_EVEN)) - (1 << 23)


# name: the inputs with another answer, and that answer
CONTROLS = {"a stretch of x - 1 longer by one at each end": {x: x - 1 for x in ANSWERS if SELF[x] and not all(SELF.get(x + d, True) for d in (-1, 1))},
            "a stretch of x - 1 shorter by one at each end": {x: x for x in ANSWERS if not SELF[x] and any(SELF.get(x + d, False) for d in (-1, 1))},
            "asinh x rounded once": {x: exact(x) for x, answer in ANSWERS.items() if exact(x) != answer}}


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(CONTROLS).index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = (emu / "device_math.h").read_text()
        if text.count(LINE) != 1: return [f"{control}: its place is not once in the header, so the control has to be written anew"], 1
        if control == "asinh x rounded once": new = "    if (abs(x) < 0x1p-10f && x != 0.0f) return float(::asinh(double(x)));\n"
        else: new = "".join(f"    if (code(x) == 0x{x:08X}u) return word(0x{answer:08X}u);\n" for x, answer in CONTROLS[control].items())
        (out / "device_math.h").write_text(text.replace(LINE, LINE + new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == 3 * len(ANSWERS) and refused == (total if wrong else 3 * len(CONTROLS[control]) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert all(answer in (x, x - 1) for x, answer in ANSWERS.items()) and all(CONTROLS.values())
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
