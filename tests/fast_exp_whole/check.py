"""Replay a GB10's __expf and __exp10f of whole numbers, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/fast_exp_whole/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy in which whole numbers have more
accurate answers than the GPU's. Each control has to be refused for exactly the inputs that it changes, as the table itself tells. PREFIX is the include directory of an installed package, in
the place of this tree's emu/."""
import decimal, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ROUNDED, POWERS = "the exact value rounded once", "10^3, 10^5, 10^6, 10^7, 10^9 and 10^10 exact"  # a float has these, and the regular test has none of the six
CONTROLS = (ROUNDED, POWERS)
SIX = (3, 5, 6, 7, 9, 10)
ANSWERS = {(name, int(x)): {"keep": int(keep, 16), "ftz": int(ftz, 16)} for name, x, keep, ftz in map(str.split, (HERE / "points.txt").read_text().splitlines())}


def exact(name, x, mode):
    """e^x or 10^x rounded once. With -ftz=true a subnormal answer is 0."""
    with decimal.localcontext(decimal.Context(prec=80)):
        v = decimal.Decimal(x).exp() if name == "__expf" else decimal.Decimal(10) ** x
        two, power = decimal.Decimal(2), -126
        while power < 127 and v >= two ** (power + 1): power += 1
        word = (power + 126 << 23) + int((v / two ** (power - 23)).to_integral_value(decimal.ROUND_HALF_EVEN))
        return 0 if mode == "ftz" and word < 0x00800000 else word


def due(control, mode): return sum(exact(name, x, mode) != answer[mode] for (name, x), answer in ANSWERS.items() if control == ROUNDED or (name == "__exp10f" and x in SIX))


def moved(text, control):
    """The header with other answers for whole numbers, or None where a function is not once in it."""
    for function, value in {"__expf": "::exp(double(x))", "__exp10f": "::pow(10.0, double(x))"}.items():
        head = f"CUDA_EMU_FAST(float, {function}, (float x), "
        if text.count(head) != 1: return None
        if control == ROUNDED: new = f"if (x == ::rint(double(x))) {{ const float v = float({value}); return kFtz && v < 0x1p-126f ? 0.0f : v; }} "
        else: new = f"if ({' || '.join(f'x == {n}.0f' for n in SIX)}) return float({value}); " if function == "__exp10f" else ""
        text = text.replace(head, head + new)
    return text


def replay(job):
    build, mode, control, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{CONTROLS.index(control) if control else 'header'}")
    out.mkdir()
    if control:
        text = moved((emu / "fast_math.h").read_text(), control)
        if text is None: return [f"{control}: a function is not once in the header, so the control has to be written anew"], 1
        (out / "fast_math.h").write_text("#include <cmath>\n" + text)
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode],
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if control else ([], ["wrong"]):
        r = subprocess.run([out / "check", HERE / "points.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if control else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = total == len(ANSWERS) and refused == (total if wrong else due(control, mode) if control else 0)
        lines.append(f"{build} {mode}, {control or ('words made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    assert len(ANSWERS) == 278 and all(due(control, mode) for control in CONTROLS for mode in MODES)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, control, emu, work) for b in BUILDS for m in MODES for control in (None, *CONTROLS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
