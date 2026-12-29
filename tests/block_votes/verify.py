# SPDX-License-Identifier: Apache-2.0
"""Check the spellings, then the values with the header as it is and with one fault each.

    python3 -IB tests/block_votes/verify.py"""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "emu"
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-strict-aliasing",
         "-fno-extern-tls-init", "-U_FORTIFY_SOURCE"]
CORE_PATHS = [f"-I{CORE}", f"-I{CORE / 'include'}"]
CLEAN = "9 launches, 216 block votes, 82944 thread results\n"
# Name: the text, its replacement, and the first wrong result.
FAULTS = {
    "only warp zero votes": ("pending += (p != 0);", "pending += (threadIdx.x < 32 && p != 0);",
                             "ascending, width 96, count: block 0 round 1 thread 0 expected 96 got 32\n"),
    "the raw predicates are added": ("pending += (p != 0);", "pending += p;",
                                     "ascending, width 32, count: block 0 round 1 thread 0 expected 32 got 394704\n"),
    "AND is an OR": ("pending == int(blockDim.x)", "pending != 0",
                     "ascending, width 32, and: block 0 round 2 thread 0 expected 0 got 1\n"),
    "AND is the count": ("pending == int(blockDim.x)", "pending",
                         "ascending, width 32, and: block 0 round 1 thread 0 expected 1 got 32\n"),
    "a vote keeps the votes before it": ("arrived = pending = 0;", "arrived = 0;",
                                         "ascending, width 32, count: block 0 round 2 thread 0 expected 1 got 33\n"),
}


def spellings():
    names = ("OR", "COUNT", "AND")
    for op in ("COUNT", "AND"):
        call = f"__syncthreads_{op.lower()}"
        use = f"int f(int x) {{ return {call}(x); }}\n"
        others = [n for n in names if n != op]
        for label, enabled, code in (("disabled", [], use), ("disabled beside the others", others, use),
                                     ("a function of the caller", others, f"int {call}(int x) {{ return x; }}\n"),
                                     ("enabled", [op], use)):
            source = "".join(f"#define CUDA_EMU_ENABLE_SYNCTHREADS_{n}\n" for n in enabled) + '#include "cuda_builtins.h"\n' + code
            r = subprocess.run(["g++", *FLAGS, *CORE_PATHS, "-fsyntax-only", "-x", "c++", "-"], input=source,
                               capture_output=True, text=True, timeout=120)
            refused = r.returncode == 1 and any("error:" in l and call in l for l in r.stderr.splitlines())
            if not refused if label.startswith("disabled") else r.returncode:
                raise SystemExit(f"{call}, {label}: {r}")
            print("ok", call, label, flush=True)


def values(folder):
    good = (CORE / "cuda_builtins.h").read_text()
    for name, (old, _, _) in FAULTS.items():
        if good.count(old) != 1:
            raise SystemExit(f"cuda_builtins.h has not one place for the fault: {name}")
    objects = []
    for name in ("api", "cuda_emu"):
        objects.append(folder / f"{name}.o")
        subprocess.run(["g++", *FLAGS, *CORE_PATHS, "-c", CORE / f"{name}.cpp", "-o", objects[-1]], check=True, timeout=300)
    program = folder / "block_votes"
    for name, old, new, first in [("the header as it is", "", "", None)] + [(n, *f) for n, f in FAULTS.items()]:
        (folder / "cuda_builtins.h").write_text(good.replace(old, new) if old else good)
        subprocess.run(["g++", f"-I{folder}", *FLAGS, *CORE_PATHS, Path(__file__).with_name("check.cpp"), *objects, "-o", program],
                       check=True, timeout=300)
        r = subprocess.run([program, "values"], capture_output=True, text=True, timeout=120)
        want = (0, CLEAN, "") if first is None else (1, "", first)
        if (r.returncode, r.stdout, r.stderr) != want:
            raise SystemExit(f"{name}: {r}")
        print("ok", name + ":", (r.stdout + r.stderr).strip(), flush=True)


if __name__ == "__main__":
    spellings()
    with tempfile.TemporaryDirectory() as temp:
        values(Path(temp))
