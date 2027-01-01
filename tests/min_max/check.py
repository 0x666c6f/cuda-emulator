"""Compare CUDA's min and max with a GB10's answers, on the CPU and by itself: it needs g++ and the headers alone.

    python3 -IB tests/min_max/check.py [PREFIX]

It builds check.cpp as Debug (-O0) and Release (-O3), each with subnormals kept and as with -ftz=true, with device_math.h alone, behind cuda_emu.h and behind the device_common.h of nvcc.h, which has its own overloads, and compares the digest of all
4,096 answers of each of the 38 forms. The controls are copies of the header with a wrong rule, and each has to be refused for exactly the forms that use the rule. PREFIX is the include
directory of an installed package, in the place of this tree's emu/."""
import hashlib, os, pathlib, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
BUILDS = {"Debug": ["-O0", "-g"], "Release": ["-O3", "-DNDEBUG"]}
MODES = {"keep": [], "ftz": ["-DCUDA_EMU_FTZ"]}
SIZE = 8 * 4096
two = lambda *kinds: {f"{f}_{k}" for f in ("min", "max") for k in kinds}
# name: the text of the header, what stands there instead, and the forms that change in each mode
FAULTS = {"a plain comparison of two floats": ("f(float a, float b) { return cuda_emu_f##f(a, b); }", "f(float a, float b) { return b before a ? b : a; }", {"keep": two("float"), "ftz": two("float")}),
          "a plain comparison of two doubles": ("f(double a, double b) { return cuda_emu_f##f(a, b); }", "f(double a, double b) { return b before a ? b : a; }", {"keep": two("double"), "ftz": two("double")}),
          "the double's NaN in the place of the float's": ("cuda_emu_f##f(b, emu::device_math::Functions::wide(a))", "cuda_emu_f##f(emu::device_math::Functions::wide(a), b)", {"keep": two("float_double"), "ftz": two("float_double")}),
          "a double beside a float as a float": ("f(double a, float b) { return cuda_emu_f##f(a, emu::device_math::Functions::wide(b)); }", "f(double a, float b) { return cuda_emu_f##f(float(a), b); }", {"keep": two("double_float"), "ftz": two("double_float")}),
          "subnormal floats beside a double kept": ("return double(FTZ && v != v ? word(0x7FFFFFFFu) : in(v));", "return double(FTZ && v != v ? word(0x7FFFFFFFu) : v);", {"keep": set(), "ftz": two("float_double", "double_float")}),
          "int beside unsigned with its sign": ("{ return u##f(unsigned(a), b); }", "{ return unsigned(f(a, int(b))); }", {"keep": two("int_uint"), "ftz": two("int_uint")}),
          "long long beside unsigned long long with its sign": ("{ return ull##f(a, (unsigned long long)b); }", "{ return (unsigned long long)ll##f((long long)a, b); }", {"keep": two("ullong_llong"), "ftz": two("ullong_llong")})}


def golden():
    g = {m: {} for m in MODES}
    for line in (HERE / "golden.txt").read_text().splitlines():
        mode, form, digest = line.split()
        g[mode][form] = digest
    return g


def replay(job):
    build, mode, behind, fault, emu, work, want = job
    out = pathlib.Path(work, f"{build}-{mode}-{behind}-{list(FAULTS).index(fault) if fault else 'header'}")
    out.mkdir()
    if fault:
        old, new, _ = FAULTS[fault]
        text = (emu / "device_math.h").read_text()
        if text.count(old) != 1: return f"{fault}: its place is not once in the header, so the control has to be written anew", 1
        (out / "device_math.h").write_text(text.replace(old, new))
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-pthread", *BUILDS[build], *MODES[mode], *(["-DCOMMON"] if behind == "device_common.h" else ["-DBEHIND"] if behind else []),
                    f"-I{out}", f"-I{emu}", f"-I{emu / 'include'}", HERE / "check.cpp", "-o", out / "check"], check=True, timeout=120)
    data = subprocess.run([out / "check"], stdout=subprocess.PIPE, check=True, timeout=60).stdout
    if len(data) != SIZE * len(want): return f"{build} {mode}: {len(data)} bytes, not {SIZE * len(want)}", 1
    refused = {form for i, (form, digest) in enumerate(want.items()) if hashlib.sha256(data[i * SIZE:(i + 1) * SIZE]).hexdigest() != digest}
    due = FAULTS[fault][2][mode] if fault else set()
    name = f"{build} {mode}, {fault or (f'the header behind {behind}' if behind else 'the header')}"
    return f"{name}: {len(refused)} of {len(want)} forms refused{'' if refused == due else ', NOT as due: ' + ' '.join(sorted(refused ^ due))}", refused != due


def main():
    emu = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "emu"
    g = golden()
    assert all(len(v) == 38 for v in g.values()) and list(g["keep"]) == list(g["ftz"])
    jobs = [(b, m, behind, None) for b in BUILDS for m in MODES for behind in (None, "cuda_emu.h", "device_common.h")] + [("Release", m, False, fault) for m in MODES for fault in FAULTS]
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(replay, [(*j, emu, work, g[j[1]]) for j in jobs]))
    print(*(line for line, _ in done), sep="\n")
    bad = sum(b for _, b in done)
    print(f"{len(done)} builds, {bad} not as due")
    return bad != 0


if __name__ == "__main__": sys.exit(main())
