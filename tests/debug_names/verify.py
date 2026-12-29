"""python3 -IB verify.py CXX PROGRAM      the cases of gb10.txt in the emulator, then what the switch declares. No toolkit required."""
import os, pathlib, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
STOPS = {"trap": "the kernel called __trap", "brkpt": "the kernel called __brkpt, and there is no debugger", "event": "the kernel called __prof_trigger with an event outside 0 to 15"}
EVENTS = {"__prof_trigger": "3", "__brkpt": ""}
COUNTERS = [f"__pm{i}" for i in range(4)]


def arguments(name):
    """The case of device.cu as KIND EVENT WHO"""
    who = "5" if "thread 5" in name else "99" if "no one" in name else "-1"
    if name.startswith("no call"): return ["none", "0", who]
    for kind in ("trap", "brkpt"):
        if name.startswith("__" + kind): return [kind, "0", who]
    return ["event", re.search(r"-?\d+", name)[0], who]


def replay(program):
    wrong, stopped = [], 0
    lines = (HERE / "gb10.txt").read_text().splitlines()
    for line in lines:
        name, status, marks = (part.strip() for part in line.split("|"))
        args = arguments(name)
        p = subprocess.run([program, *args], capture_output=True, text=True, timeout=20)
        if status == "cudaSuccess 0": good = p.returncode == 0 and p.stdout.strip() == marks == "64 64"
        elif status == "cudaErrorLaunchFailure 719":
            stopped += 1
            thread = r"thread 5," if args[2] == "5" else r"thread \d+,"
            good = p.returncode == -6 and not p.stdout and re.search(re.escape("cuda_emu: " + STOPS[args[0]]) + r" \(block 0\.0\.0, " + thread, p.stderr)
        else: good = False
        if not good: wrong.append(f"{name}: {p.returncode} {p.stdout.strip()} {p.stderr.strip()[:200]}, the GB10 has {status}")
    print(*wrong, f"{len(lines)} cases of a GB10, {stopped} of them end the kernel, {len(wrong)} wrong", sep="\n")
    return not wrong and len(lines) == 32 and stopped == 10


def switch(cxx, core, names=(*EVENTS, *COUNTERS)):
    """What compiles with the switch and without it. Returns the number of cases, and those that do not go as wanted."""
    def compiles(source, *flags):
        p = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", *flags, "-I", core, "-I", core / "include", "-fsyntax-only", "-x", "c++", "-"], input='#include "cuda_builtins.h"\n' + source, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        return None if p.returncode == 0 else p.stderr
    on, cases = "-DCUDA_EMU_DEBUG_NAMES", []
    def want(title, error, source, *flags): cases.append((title, error, source, flags))
    def wrong(case):
        title, error, source, flags = case
        got = compiles(source, *flags)
        return (got is None) != (error is None) or error and not re.search(error, got)
    refused = "no hardware performance counters to read|use of deleted function"
    for name in names:
        call = f"{name}({EVENTS.get(name, '')})"
        use = f"__global__ void k() {{ (void){call}; }}\n" if name in COUNTERS else f"__global__ void k() {{ {call}; }}\n"
        for others in ([], ["-DCUDA_EMU_TRAP"]): want(f"{name} without the switch", f"{name}.* was not declared", use, *others)
        want(f"{name} with the switch", refused if name in COUNTERS else None, use, on)
        result, operand = ("unsigned int", "") if name in COUNTERS else ("void", "int" if EVENTS[name] else "")
        own = f"static inline {result} {name}({operand}) {{ {'return 7u;' if name in COUNTERS else ''} }}\n"
        want(f"own {name} without the switch", None, own + use)
        want(f"own {name} with the switch", "error", own + use, on)
        if name in COUNTERS:
            want(f"{name} in a dead branch", refused, f"__global__ void k() {{ if (false) (void){call}; }}\n", on)
            want(f"{name} in a template nobody uses", refused, f"template <class T> __device__ unsigned f(T) {{ return {call}; }}\n", on)
    want("the switch alone", None, "", on); want("the switch in C++20", None, "", on, "-std=c++20"); want("both switches", None, "__device__ void f(int n) { if (n) __trap(); else __brkpt(); }\n", on, "-DCUDA_EMU_TRAP")
    with ThreadPoolExecutor(min(4, os.cpu_count())) as pool: return len(cases), [case[0] for case, bad in zip(cases, pool.map(wrong, cases)) if bad]


def main():
    cxx, program = sys.argv[1:]
    good = replay(program)
    with tempfile.TemporaryDirectory() as work:
        tmp = pathlib.Path(work)
        n, wrong = switch(cxx, CORE)
        print(*wrong, f"{n} cases of the switch, {len(wrong)} wrong", sep="\n")
        # Faults: names there without the switch, and a counter that gives a number
        fault = tmp / "emu"; (fault / "include").mkdir(parents=True)
        for d in (".", "include"): [(fault / d / p.name).write_text(p.read_text()) for p in (CORE / d).iterdir() if p.suffix == ".h"]
        header = (fault / "cuda_builtins.h").read_text()
        for title, name, old, new in (("on by default", "__brkpt", "#ifdef CUDA_EMU_DEBUG_NAMES\n", "#if 1\n"), ("a made-up counter", "__pm2", "CUDA_EMU_NO_COUNTER unsigned int __pm2(void);", "static inline unsigned int __pm2(void) { return 0; }")):
            if header.count(old) != 1: sys.exit(f"{title}: the line is not where it was")
            (fault / "cuda_builtins.h").write_text(header.replace(old, new))
            n, noticed = switch(cxx, fault, [name])
            print(f"fault, {title}: {len(noticed)} of {n} cases notice it")
            good = good and noticed
    return not (good and not wrong)


if __name__ == "__main__": sys.exit(main())
