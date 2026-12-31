"""Replay a GB10's logb and ilogb of doubles, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/logb_double/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with FP32 subnormals kept and as with -ftz=true, which must not matter: with the header as it is, and as controls with a
copy that has another rule. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import hashlib, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
ALL = "32f082bf773abb6ea2c325425e778dc181a1bf6e5087ccee0abe85bb6863f132"  # a GB10's 12,276 answers for `check all`
EXPONENT = "a < 0x0010000000000000u ? -1011 - __builtin_clzll(a) : int(a >> 52) - 1023;"
LOGB = "return bits<double>(a == 0x7FF0000000000000u ? a : w | 0x0008000000000000u);"
ZERO = "return a ? double(exponent(a)) : -__builtin_inf();"
ILOGB = "return a == 0u || a > 0x7FF0000000000000u ? -2147483647 - 1 : a == 0x7FF0000000000000u ? 2147483647 : exponent(a);"
FAULTS = {"an exponent one too large": (EXPONENT, EXPONENT.replace("1011", "1010").replace("1023", "1022")),
          "a subnormal exponent one too large": (EXPONENT, EXPONENT.replace("1011", "1010")),
          "the bare exponent field": (EXPONENT, "int(a >> 52) - 1023;"),
          "subnormal numbers as 0": (ZERO, "return a >> 52 ? double(exponent(a)) : -__builtin_inf();"),
          "infinity for 0": (ZERO, ZERO.replace("-__builtin", "__builtin")),
          "-infinity for itself": (LOGB, LOGB.replace("? a :", "? w :")),
          "a signaling NaN stays": (LOGB, LOGB.replace(" | 0x0008000000000000u", "")),
          "one NaN for all": (LOGB, LOGB.replace("w | 0x0008000000000000u", "uint64_t(0x7FF8000000000000u)")),
          "ilogb of 0 and NaN as in the C library on ARM": (ILOGB, "return a == 0u ? -2147483647 : a >= 0x7FF0000000000000u ? 2147483647 : exponent(a);")}
NUMBERS = 548


def numbers():
    """The answers that have an exponent: two for each input that is a number and not 0."""
    return 2 * sum(0 < int(line.split()[0], 16) & 0x7FFFFFFFFFFFFFFF < 0x7FF0000000000000 for line in (HERE / "numbers.txt").read_text().splitlines())


def replay(job):
    build, mode, fault, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new) = (emu / "device_math.h").read_text(), FAULTS[fault]
        if text.count(old) != 1: return [f"{fault}: its place is not once in the header, so the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([],) if fault else ([], ["logb"], ["ilogb"]):
        r = subprocess.run([out / "check", HERE / "numbers.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if fault else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == numbers() if fault == "an exponent one too large" else 0 < refused < total if fault else refused == 0
        lines.append(f"{build} {mode}, {fault or (f'each {wrong[0]} made wrong' if wrong else 'the header')}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 2 * NUMBERS
    if fault in (None, "an exponent one too large"):
        same = hashlib.sha256(subprocess.run([out / "check", "all"], stdout=subprocess.PIPE, check=True, timeout=60).stdout).hexdigest() == ALL
        good = same == (fault is None)
        lines.append(f"{build} {mode}, {fault or 'the header'}: every power of two and its neighbors {'as on' if same else 'not as on'} a GB10{'' if good else ', NOT as due'}")
        bad += not good
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, fault, emu, work) for b in BUILDS for m in MODES for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
