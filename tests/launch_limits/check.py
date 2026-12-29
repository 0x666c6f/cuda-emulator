# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp with the core, then with copies of the core that have one fault each. Every copy must have exactly the cases wrong that it is meant to.

    python3 -IB tests/launch_limits/check.py

A copy without a limit starts a launch over it, and the first thread of that ends the process. So none runs a large grid through."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FLAGS = (
    "-std=c++17 -O2 -Wall -Wextra -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off"
).split()
CASES = 168
EMPTY = '  if (!grid.x || !grid.y || !grid.z) stop("a launch of an empty grid");\n'
GRID = '  if (grid.x > 0x7FFFFFFFu || grid.y > 65535u || grid.z > 65535u) stop("a larger grid than a device takes");\n'
BLOCK = '  if (dims.x > 1024u) stop("a larger block than a device takes");\n'
SIZES = EMPTY + GRID + BLOCK
COUNT = "  ++launches;"
START = "  if (races_launch) races_launch();\n"
SHAPE = "  if (threads == 0 || threads % 32u"
ORDER = "  BlockOrder blocks(clusters);\n"
# Name: the texts with their replacements, and how many cases are wrong then.
FAULTS = {
    "an empty grid passes in x": ({"!grid.x || ": ""}, 3),
    "an empty grid passes in y": ({"!grid.y || ": ""}, 3),
    "an empty grid passes in z": ({" || !grid.z": ""}, 3),
    "no limit on the grid's x": ({"grid.x > 0x7FFFFFFFu || ": ""}, 3),
    "no limit on the grid's y": ({"grid.y > 65535u || ": ""}, 3),
    "no limit on the grid's z": ({" || grid.z > 65535u": ""}, 3),
    "no limit on the block": ({BLOCK: ""}, 3),
    "the grid's x one short": ({"grid.x > 0x7FFFFFFFu": "grid.x > 0x7FFFFFFEu"}, 12),
    "the grid's y one short": ({"grid.y > 65535u": "grid.y > 65534u"}, 12),
    "the grid's z one short": ({"grid.z > 65535u": "grid.z > 65534u"}, 12),
    "the block one warp short": ({"dims.x > 1024u": "dims.x > 992u"}, 15),
    "counted before the sizes are looked at": ({COUNT: "", SIZES: COUNT + "\n" + SIZES}, 22),
    "the race check told before the sizes are looked at": ({START: "", SIZES: START + SIZES}, 22),
    "the sizes before the orders": ({SIZES: "", ORDER: SIZES + ORDER}, 15),
    "the sizes before all other limits": ({SIZES: "", SHAPE: SIZES + SHAPE}, 36),
}


def need(ok, what, detail=""):
    if not ok:
        sys.exit(f"FAIL {what}\n{detail}")
    print("ok", what, flush=True)


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=300)


def compiled(source, out, *options):
    result = run("g++", *FLAGS, *options, "-I", ROOT / "emu", "-I", ROOT / "emu/include", "-c", source, "-o", out)
    need(result.returncode == 0 and not result.stderr, f"{out.name} builds without warnings", result.stderr)


def judged(out, core, name, wrong):
    program = out / f"{core.stem}-program"
    result = run("g++", out / "check.o", out / "api.o", core, "-o", program)
    need(result.returncode == 0, f"{core.name} links", result.stderr)
    result = run(program)
    want = f"{CASES} cases, {wrong} not as declared\n"
    need((result.returncode, result.stdout) == (int(wrong != 0), want), f"{name}: {result.stdout.rstrip()}", f"want {want}{result.stderr}")


def main():
    inside = run(sys.executable, "-IB", ROOT / "tests/launch_inside/source.py", ROOT)
    need(inside.returncode == 0, "a launch inside another one is refused first", inside.stdout)
    good = (ROOT / "emu/cuda_emu.cpp").read_text()
    for name, (changes, _) in FAULTS.items():
        for old in changes:
            if good.count(old) != 1:
                sys.exit(f"FAIL cuda_emu.cpp has not one place for the fault: {name}")
    with tempfile.TemporaryDirectory(prefix="launch-limits-") as temp:
        out = Path(temp)
        compiled(HERE / "check.cpp", out / "check.o")
        compiled(ROOT / "emu/api.cpp", out / "api.o")
        compiled(ROOT / "emu/cuda_emu.cpp", out / "core.o")
        judged(out, out / "core.o", "the core", 0)

        def fault(i, name, changes, wrong):
            text = good
            for old, new in changes.items():
                text = text.replace(old, new)
            emu = out / f"fault{i}"
            emu.mkdir()
            (emu / "cuda_emu.cpp").write_text(text)
            core = out / f"fault{i}.o"
            compiled(emu / "cuda_emu.cpp", core, "-w")
            judged(out, core, f"found: {name}", wrong)

        with ThreadPoolExecutor(4) as pool:
            for job in [pool.submit(fault, i, name, *entry) for i, (name, entry) in enumerate(FAULTS.items())]:
                job.result()


if __name__ == "__main__":
    main()
