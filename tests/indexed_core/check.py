"""Build and check the core's indexed shuffle, then a copy of the core with the uniform index fault."""

from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FLAGS = (
    "-std=c++17 -O2 -Wall -Wextra -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off"
).split()
GOOD = "read(l, l[i]->in[1] & 31u)->in[0]"
UNIFORM = "read(l, l[0]->in[1] & 31u)->in[0]"
REFUSED = {
    "mask": "the lanes in the mask of a vote, shuffle, reduction or match are at different instructions",
    "width": "the width of a shuffle is no power of two up to 32",
    "caller": "the mask of a shuffle does not have the calling lane",
}
# Without the opt-in the name is free for a caller's own.
OWN_NAME = """#include "cuda_builtins.h"
template <class T>
static inline T __shfl_sync(uint32_t, T v, uint32_t) { return v; }
uint32_t use(uint32_t v) { return __shfl_sync(0xffffffffu, v, 0u); }
"""
WIDE = """#include "cuda_emu.h"
struct Pair { int a, b; };
Pair use(Pair v) { return emu::shuffle_index(0xffffffffu, v, 0u); }
"""


def need(ok, what):
    if not ok:
        sys.exit(f"FAIL {what}")
    print("ok", what, flush=True)


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True)


def build(emu, program):
    deps = program.with_suffix(".d")
    result = run("g++", *FLAGS, "-I", emu, "-I", emu / "include", "-MD", "-MF", deps,
                 HERE / "check.cpp", "-c", "-o", program.with_suffix(".o"))
    if result.returncode == 0:
        result = run("g++", *FLAGS, "-I", emu, "-I", emu / "include", program.with_suffix(".o"),
                     emu / "api.cpp", emu / "cuda_emu.cpp", "-o", program)
    need(result.returncode == 0 and not result.stderr, f"{program.name} builds without warnings{result.stderr}")
    used = {Path(p).resolve() for p in deps.read_text().replace("\\\n", " ").split() if p.endswith("cuda_emu.h")}
    need(used == {(emu / "cuda_emu.h").resolve()}, f"{program.name} includes only its own emu/cuda_emu.h")


def lines(wrong):
    return "".join(f"seed {seed} {kind}: {text}\n" for seed in (1, 2, 3) for kind, text in wrong.items())


def main():
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        build(ROOT / "emu", out / "core")
        result = run(out / "core", "values")
        clean = "0 of 64 words wrong"
        need((result.returncode, result.stdout) == (0, lines({"uint32_t": clean, "float": clean})),
             "384 words match\n" + result.stdout.rstrip())

        for mode, message in REFUSED.items():
            result = run(out / "core", mode)
            want = f"cuda_emu: {message} (block 0.0.0, thread 37, warp 1, lane 5)\n"
            need((result.returncode, result.stderr) == (-signal.SIGABRT, want),
                 f"refused {mode}: {result.stderr.rstrip()}")

        for name, text in {"own_name": OWN_NAME, "wide": WIDE}.items():
            (out / f"{name}.cpp").write_text(text)
        syntax = ["g++", *FLAGS, "-fsyntax-only", "-I", ROOT / "emu", "-I", ROOT / "emu/include"]
        result = run(*syntax, out / "own_name.cpp")
        need(result.returncode == 0, f"without the opt-in __shfl_sync is free{result.stderr}")
        result = run(*syntax, out / "wide.cpp")
        need(result.returncode != 0 and "shuffles of 32 or 64 bits" in result.stderr, "a struct of 64 bits does not compile")

        shutil.copytree(ROOT / "emu", out / "fault")
        source = out / "fault/cuda_emu.cpp"
        text = source.read_text()
        need(text.count(GOOD) == 1, "the core has one place for the fault")
        source.write_text(text.replace(GOOD, UNIFORM))
        build(out / "fault", out / "uniform")
        result = run(out / "uniform", "values")
        want = lines({
            "uint32_t": "58 of 64 words wrong, thread 1 has 0xd1915111 for 0xc3834303",
            "float": "58 of 64 words wrong, thread 1 has 0xff800002 for 0xffc00000",
        })
        need((result.returncode, result.stdout) == (1, want), "the uniform index is rejected\n" + result.stdout.rstrip())


if __name__ == "__main__":
    main()
