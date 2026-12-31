"""Compare min and max of two numbers of a type narrower than an int with a GB10's, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/min_max_narrow/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), with cuda_emu.h alone and with device_math.h behind it and before it: with the header as it is, and as controls with a copy that converts
wrongly. char has no sign, as where the GB10's words were made. Each control has to be refused for exactly the forms that it changes. PREFIX is the include directory of an installed package, in the place of this tree's emu/."""
import hashlib, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
RESULT = "std::conditional_t<std::is_integral_v<T> && sizeof(T) < sizeof(int), int, T>"
BODIES = ("return b < a ? b : a;", "return a < b ? b : a;")
FORMS = [line.split(maxsplit=1) for line in (HERE / "golden.txt").read_text().splitlines()]  # the digest of a form's words, and its name
SIGNED = {f"{f} {t}" for f in ("min", "max") for t in ("signed char", "short")}
FAULTS = {"the answer keeps the type": (RESULT, "T", lambda name: True),
          "the answer is unsigned": (RESULT, RESULT.replace("int, T>", "unsigned, T>"), lambda name: True),
          "max is compared as unsigned": (BODIES[1], "return unsigned(a) < unsigned(b) ? b : a;", lambda name: name in SIGNED and name.startswith("max"))}
SIZE = 12 << 16


def replay(job):
    build, order, fault, emu, work = job
    out = pathlib.Path(work, f"{build}-{order}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        text, (old, new, _) = (emu / "cuda_emu.h").read_text(), FAULTS[fault]
        if text.count(old) != (2 if old == RESULT else 1): return [f"{fault}: its place is not in the header as before, so the control has to be written anew"], 1
        for header in emu.glob("*.h"): (out / header.name).write_bytes(header.read_bytes())  # they include the cuda_emu.h beside them
        (out / "cuda_emu.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-funsigned-char", "-Wall", "-Wextra", "-Wno-bool-operation", "-ffp-contract=off", f"-DORDER={order}", *BUILDS[build], f"-I{out}", f"-I{emu}",
                    f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check", "-pthread"], check=True, timeout=150, stderr=subprocess.DEVNULL if fault else None)
    data = subprocess.run([out / "check"], stdout=subprocess.PIPE, check=True, timeout=60).stdout
    wrong = [name for k, (digest, name) in enumerate(FORMS) if hashlib.sha256(data[k * SIZE:k * SIZE + SIZE]).hexdigest() != digest]
    due = [name for _, name in FORMS if fault and FAULTS[fault][2](name)]
    good = wrong == due and len(data) == SIZE * len(FORMS) == SIZE * 12
    where = ("cuda_emu.h", "cuda_emu.h, device_math.h", "device_math.h, cuda_emu.h")[order]
    return [f"{build}, {where}, {fault or 'the header'}: {len(wrong)} of {len(FORMS)} forms refused{'' if good else ', NOT as due: ' + ', '.join(wrong)}"], not good


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(b, order, fault, emu, work) for b in BUILDS for order in range(3) for fault in (None, *FAULTS)]))
    for lines, _ in done: print(*lines, sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
