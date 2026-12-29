"""Replay a GB10's jnf where its downward recurrence comes to 1e15 and is scaled, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/jn_rescale/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true: with the header as it is, and as controls with a copy whose
limit is one word lower or higher. The controls have to be refused. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
LIMIT = "if (gt(abs(next), 1e15f))"  # 1e15f is 58635FA9
SHIFTS = {"one word lower": "0x58635FA8u", "one word higher": "0x58635FAAu"}
PAIRS = 60


def replay(job):
    build, mode, limit, emu, work = job
    out = pathlib.Path(work, f"{build}-{mode}-{limit}".replace(" ", "-"))
    out.mkdir()
    if limit in SHIFTS:
        text = (emu / "device_math.h").read_text()
        if text.count(LIMIT) != 1: return [f"{LIMIT} is not once in the header: the control has to be written anew"], 1
        (out / "device_math.h").write_text(text.replace(LIMIT, LIMIT.replace("1e15f", f"word({SHIFTS[limit]})")))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-ffp-contract=off", *BUILDS[build], *MODES[mode], f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}",
                    HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    lines, bad = [], 0
    for wrong in ([], ["wrong"]) if limit == "as it is" else ([],):
        r = subprocess.run([out / "check", HERE / "pairs.txt", *wrong], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL if limit in SHIFTS else None, text=True, check=True, timeout=60)
        refused, _, total, _ = r.stdout.split()
        refused, total = int(refused), int(total)
        good = refused == total if wrong else refused == 0 if limit == "as it is" else 0 < refused < total
        lines.append(f"{build} {mode}, limit {limit}{', words made wrong' if wrong else ''}: {refused} of {total} answers refused{'' if good else ', NOT as due'}")
        bad += not good or total != 3 * PAIRS
    return lines, bad


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, m, limit, emu, work) for b in BUILDS for m in MODES for limit in ("as it is", *SHIFTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} runs not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
