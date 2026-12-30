# SPDX-License-Identifier: Apache-2.0
"""Build and check emu/launch_ex.h, then copies of it with one fault each.

    python3 tests/launch_ex/check.py"""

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
CLEAN = "geometry, shared memory, arguments, order and attributes match with 3 seeds\n"
EMPTY, GRID, NONE = "a launch of an empty grid", "a larger grid than a device takes", "a launch of empty blocks"
BLOCK = "a larger block than a device takes"
HOST, INSIDE = "block 0.0.0, thread 0, warp 0, lane 0", "block 1.0.0, thread 5, warp 0, lane 5"
REFUSED = {
    "null_config": "a launch without a configuration",
    "null_kernel": "a launch without a kernel",
    "null_attributes": "launch attributes are counted and not given",
    "unknown_attribute": "a launch attribute the emulator does not have",
    "empty_x": EMPTY, "empty_y": EMPTY, "empty_z": EMPTY,
    "grid_x": GRID, "grid_y": GRID, "grid_z": GRID,
    "block_x": BLOCK, "block_y": BLOCK, "block_z": BLOCK, "block_product": BLOCK,
    "block_x_0": NONE, "block_y_0": NONE, "block_z_0": NONE,
    "smem_device": "more shared memory than a block of the device may have",
    "smem_region": "the test's shared region is too small",
    # With an empty block too, which run_grid tells before these.
    "empty_x_first": EMPTY, "empty_y_first": EMPTY, "empty_z_first": EMPTY,
    "grid_x_first": GRID, "grid_y_first": GRID, "grid_z_first": GRID,
    "block_x_first": BLOCK,
    "nested": "a launch from inside a kernel", "nested_null": "a launch from inside a kernel",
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
RUN = "run_grid(grid, block, cluster, smem, std::move(body), non_portable_clusters(kernel), preferred);"
# Name: the text, its replacement, and the mode that must find it. run_grid refuses these sizes with the same words, so only the modes that end in
# _first find a check that is gone. No copy gets as far as a kernel there.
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
    "an empty grid passes in x": ("!grid.x || ", "", "empty_x_first"),
    "an empty grid passes in y": ("!grid.y || ", "", "empty_y_first"),
    "an empty grid passes in z": (" || !grid.z", "", "empty_z_first"),
    "no limit on the grid's x": ("grid.x > 0x7FFFFFFFu || ", "", "grid_x_first"),
    "no limit on the grid's y": ("grid.y > 65535u || ", "", "grid_y_first"),
    "no limit on the grid's z": (" || grid.z > 65535u", "", "grid_z_first"),
    "no limit on the block": ("if (too_large(block))", "if (false)", "block_x_first"),
    # run_grid refuses it too, with the same words, but behind the checks of the configuration.
    "a launch inside a kernel passes": ("if (B.cur || launching())", "if (false)", "nested_null"),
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
    want = f"cuda_emu: {REFUSED[mode]} ({INSIDE if mode.startswith('nested') else HOST})\n"
    return (result.returncode, result.stdout, result.stderr) == (-signal.SIGABRT, "", want)


def main():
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


if __name__ == "__main__":
    main()
