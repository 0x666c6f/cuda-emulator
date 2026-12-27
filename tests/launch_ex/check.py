# SPDX-License-Identifier: Apache-2.0
"""Build and check emu/launch_ex.h, then copies of it with one fault each.

    python3 tests/launch_ex/check.py [SPARKPLUG_GIT_REPOSITORY]

With a repository: also the unchanged spk_launch_alone of its common.cuh, from pinned blobs."""

import hashlib
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ADAPTER = ROOT / "adapters/sparkplug"
FLAGS = (
    "-std=c++17 -O2 -Wall -Wextra -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off"
).split()
CLEAN = "geometry, shared memory, arguments, order and attributes match with 3 seeds\n"
EMPTY, GRID, WARPS = "a launch of an empty grid", "a larger grid than a device takes", "blocks are whole warps in x"
HOST, INSIDE = "block 0.0.0, thread 0, warp 0, lane 0", "block 1.0.0, thread 5, warp 0, lane 5"
REFUSED = {
    "null_config": "a launch without a configuration",
    "null_kernel": "a launch without a kernel",
    "null_attributes": "launch attributes are counted and not given",
    "unknown_attribute": "a launch attribute the emulator does not have",
    "empty_x": EMPTY, "empty_y": EMPTY, "empty_z": EMPTY,
    "grid_x": GRID, "grid_y": GRID, "grid_z": GRID,
    "block_x": "a larger block than a device takes",
    "block_empty": WARPS, "block_part": WARPS, "block_y": WARPS, "block_z": WARPS,
    "smem_device": "more shared memory than a block of the device may have",
    "smem_region": "the test's shared region is too small",
    "nested": "a launch from inside a kernel",
}
# What a program must not compile, by what the compiler says. The first compiles.
CALLS = {
    "a plain call": ("void k(int, float) {}", "1, 2.0", None),
    "an argument too few": ("void k(int, float) {}", "1", "one argument for each parameter"),
    "an argument too many": ("void k(int, float) {}", "1, 2.0, 3", "one argument for each parameter"),
    "a reference parameter": ("int v; void k(int&) {}", "v", "a kernel's parameters are plain values"),
    "a parameter with a destructor": ("struct D { ~D() {} }; void k(D) {}", "D()", "a kernel's parameters are plain values"),
    "an argument of another type": ("void k(int*) {}", "2.0", "no match for call to"),
}
RUN = "run_grid(grid, block, smem, std::move(body));"
# Name: the text, its replacement, and the mode that must find it.
FAULTS = {
    "the grid's x and y swapped": (RUN, RUN.replace("grid,", "dim3(grid.y, grid.x, grid.z),"), "values"),
    "the grid's z dropped": (RUN, RUN.replace("grid,", "dim3(grid.x, grid.y),"), "values"),
    "blocks of one warp": (RUN, RUN.replace("block,", "32,"), "values"),
    "no shared memory": (RUN, RUN.replace("smem,", "0,"), "values"),
    "the grid run twice": (RUN, "run_grid(grid, block, smem, body); " + RUN, "values"),
    "a conversion for each thread": ("[&](K... given)", "[&](auto&&... given)", "values"),
    "attributes read when none are counted": ("if (count && !attrs)", "if (attrs && attrs[0].id > 1)", "values"),
    "the last launch's block in a message": ("B.idx = {0, 0, 0};", "", "null_config"),
    "no check of the configuration": ("if (!config)", "if (false)", "null_config"),
    "no check of the kernel": ("if (!kernel)", "if (false)", "null_kernel"),
    "no check of the attributes": ("if (count && !attrs)", "if (false)", "null_attributes"),
    "only the first attribute checked": ("i < count", "i < count && i < 1", "unknown_attribute"),
    "an empty grid passes in x": ("!grid.x || ", "", "empty_x"),
    "an empty grid passes in y": ("!grid.y || ", "", "empty_y"),
    "an empty grid passes in z": (" || !grid.z", "", "empty_z"),
    "no limit on the grid's y": ("grid.y > 65535u || ", "", "grid_y"),
    "no limit on the block": ("if (block.x > 1024u)", "if (false)", "block_x"),
    "a launch inside a kernel passes": ("if (B.cur)", "if (false)", "nested"),
}
BLOBS = {
    "kernels/common.cuh": "2c79fd93b7a66a3aaa7be7acba1f725ba1280df0",
    "kernels/spk_l2hint.cuh": "6953fb429aea760860ea70a050d0a502f9552d68",
    "include/sparkplug_cuda.h": "53dc3b5d568a7fd207349b98ce138fe1fef57589",
    "shim/rt_internal.h": "d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0",
}


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}")
    print("ok", what, flush=True)


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=300)


def build(emu, program):
    """The launch header is a template: only check.cpp sees it, so the core's objects serve every copy."""
    result = run("g++", *FLAGS, "-I", emu, "-I", emu / "include", HERE / "check.cpp",
                 *program.parent.glob("core_*.o"), "-o", program)
    need(result.returncode == 0 and not result.stderr, f"{program.name} builds without warnings", result.stderr)


def refused(result, mode):
    want = f"cuda_emu: {REFUSED[mode]} ({INSIDE if mode == 'nested' else HOST})\n"
    return (result.returncode, result.stdout, result.stderr) == (-signal.SIGABRT, "", want)


def route(repo, out):
    crate = out / "crates/sparkplug-cuda"
    pins = {p.split("sparkplug-cuda/")[1]: h for h, p in (l.split() for l in (ADAPTER / "source.sha256").read_text().splitlines())}
    for path, blob in BLOBS.items():
        data = subprocess.run(["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", blob],
                              capture_output=True, check=True, timeout=30).stdout
        need(hashlib.sha256(data).hexdigest() == pins[path], f"{path} is the adapter's pinned file")
        (crate / path).parent.mkdir(parents=True, exist_ok=True)
        (crate / path).write_bytes(data)
    includes = [f"-I{p}" for p in (ADAPTER, crate / "kernels", crate / "include", ROOT / "emu/include", ROOT / "emu")]
    said = set()
    for name, define in {"recorded": ["-DRECORD"], "direct": []}.items():
        result = run("g++", *FLAGS, "-Wno-unused-parameter", "-Wno-unused-function", *define, *includes, HERE / "route.cpp",
                     ADAPTER / "runtime.cpp", *out.glob("core_*.o"), "-o", out / name)
        need(result.returncode == 0, f"the {name} route builds", result.stderr)
        result = run(out / name)
        need(result.returncode == 0 and "WRONG" not in result.stdout and result.stdout.count(": ok") == 6,
             f"the {name} route\n{result.stdout.rstrip()}")
        said.add(result.stdout)
    need(len(said) == 1, "both routes give the same results")


def main():
    if len(sys.argv) > 2:
        sys.exit("usage: check.py [SPARKPLUG_GIT_REPOSITORY]")
    with tempfile.TemporaryDirectory(prefix="launch-ex-") as temp:
        out = Path(temp)
        for name in ("api", "cuda_emu"):
            result = run("g++", *FLAGS, "-I", ROOT / "emu", "-I", ROOT / "emu/include", "-c", ROOT / f"emu/{name}.cpp",
                         "-o", out / f"core_{name}.o")
            need(result.returncode == 0, f"{name}.cpp builds", result.stderr)
        build(ROOT / "emu", out / "launch_ex")
        result = run(out / "launch_ex", "values")
        need((result.returncode, result.stdout, result.stderr) == (0, CLEAN, ""), result.stdout.rstrip())
        for mode in REFUSED:
            result = run(out / "launch_ex", mode)
            need(refused(result, mode), f"refused {mode}: {result.stderr.rstrip()}")

        for name, (kernel, args, message) in CALLS.items():
            source = out / "call.cpp"
            source.write_text(f'#include "launch_ex.h"\n{kernel}\nint use(const cudaLaunchConfig_t* c) '
                              f"{{ return cudaLaunchKernelEx(c, k, {args}); }}\n")
            result = run("g++", *FLAGS, "-fsyntax-only", "-I", ROOT / "emu", "-I", ROOT / "emu/include", source)
            if message is None:
                need(result.returncode == 0, f"{name} compiles", result.stderr)
            else:
                need(result.returncode != 0 and message in result.stderr, f"{name} does not compile", result.stderr)

        good = (ROOT / "emu/launch_ex.h").read_text()
        for i, (name, (old, new, mode)) in enumerate(FAULTS.items()):
            if good.count(old) != 1:
                sys.exit(f"FAIL launch_ex.h has not one place for the fault: {name}")
            emu = out / f"fault{i}"
            shutil.copytree(ROOT / "emu", emu)
            (emu / "launch_ex.h").write_text(good.replace(old, new))
            result = run("g++", *FLAGS, "-w", "-I", emu, "-I", emu / "include", HERE / "check.cpp",
                         *out.glob("core_*.o"), "-o", emu / "check")
            if result.returncode:
                sys.exit(f"FAIL the copy does not build: {name}\n{result.stderr}")
            result = run(emu / "check", mode)
            found = result.returncode != 0 if mode == "values" else not refused(result, mode)
            said = (result.stdout + result.stderr).splitlines()
            need(found, f"found: {name} ({said[0] if said else f'returned {result.returncode}'})")
        if len(sys.argv) == 2:
            route(sys.argv[1], out)
        else:
            print("not run: the route of common.cuh, which needs a Sparkplug repository")


if __name__ == "__main__":
    main()
