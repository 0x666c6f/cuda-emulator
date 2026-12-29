# SPDX-License-Identifier: Apache-2.0
"""Build hosts.cpp with the header as it is and with one fault in it each, and compare every line. Then the comma in a predicate.

    python3 -IB tests/block_votes/hosts.py

The two host threads take turns, so a state that both use is no data race here, and the wrong numbers are always the same."""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "emu"
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-strict-aliasing",
         "-fno-extern-tls-init", "-U_FORTIFY_SOURCE", "-pthread"]
PATHS = [f"-I{CORE}", f"-I{CORE / 'include'}"]
VOTES = (
    "the votes, host 0: 245760 words, 0 unlike\n"
    "the votes, host 1: 122880 words, 0 unlike\n"
    "the votes: 3840 turns, the other one inside a launch at 3839\n"
)
CONTROLS = (
    "shared state, turns between the votes, host 0: 245760 words, 0 unlike\n"
    "shared state, turns between the votes, host 1: 122880 words, 0 unlike\n"
    "shared state, turns between the votes: 3840 turns, the other one inside a launch at 3839\n"
    "shared state, turns inside the votes, host 0: 245760 words, 71680 unlike, first in launch 0 block 0 round 0 thread 0, count: 0, not 128\n"
    "shared state, turns inside the votes, host 1: 122880 words, 35840 unlike, first in launch 0 block 0 round 0 thread 0, count: 0, not 32\n"
    "shared state, turns inside the votes: 3840 turns, the other one inside a launch at 3839\n"
)
TYPES = "types: 1600 words, 0 unlike\n"
COUNT_AND, OR = "#define CUDA_EMU_BLOCK_VOTE(", "#define __syncthreads_or("
# Name: the mark, the texts behind it with their replacements, and what the votes of two hosts and the types say then.
FAULTS = {
    "count and AND have one state for all host threads": (
        COUNT_AND, {"static thread_local uint32_t arrived": "static uint32_t arrived", "static thread_local int pending": "static int pending"},
        (
            "the votes, host 0: 245760 words, 40960 unlike, first in launch 0 block 0 round 0 thread 0, count: 0, not 128\n"
            "the votes, host 1: 122880 words, 20480 unlike, first in launch 0 block 0 round 0 thread 0, count: 0, not 32\n"
            "the votes: 3840 turns, the other one inside a launch at 3839\n"
        ), TYPES),
    "OR has one state for all host threads": (
        OR, {"static thread_local uint32_t arrived": "static uint32_t arrived", "static thread_local int pending": "static int pending"},
        (
            "the votes, host 0: 245760 words, 30720 unlike, first in launch 0 block 0 round 0 thread 0, or: 0, not 1\n"
            "the votes, host 1: 122880 words, 15360 unlike, first in launch 0 block 0 round 0 thread 0, or: 0, not 1\n"
            "the votes: 3840 turns, the other one inside a launch at 3839\n"
        ), TYPES),
    "count and AND take a bool": (
        COUNT_AND, {"[](int p)": "[](bool p)"}, VOTES, "types: 1600 words, 384 unlike, first for 0.5f thread 0, count: 64, not 0\n"),
    "OR takes a bool": (OR, {"[](int p)": "[](bool p)"}, VOTES, "types: 1600 words, 192 unlike, first for 0.5f thread 0, or: 1, not 0\n"),
    "any takes a bool": (
        "", {"int __any_sync(uint32_t mask, int predicate)": "int __any_sync(uint32_t mask, bool predicate)"}, VOTES,
        "types: 1600 words, 192 unlike, first for 0.5f thread 0, any: 1, not 0\n"),
    "all takes a bool": (
        "", {"int __all_sync(uint32_t mask, int predicate)": "int __all_sync(uint32_t mask, bool predicate)"}, VOTES,
        "types: 1600 words, 192 unlike, first for 0.5f thread 0, all: 1, not 0\n"),
}


def changed(text, mark, changes):
    """The first place of each text behind the mark. The macro of OR comes before the one of count and AND."""
    head, found, tail = text.partition(mark) if mark else ("", "", text)
    if mark and not found:
        raise SystemExit(f"cuda_builtins.h has no {mark}")
    for old, new in changes.items():
        if old not in tail or (not mark and tail.count(old) != 1):
            raise SystemExit(f"cuda_builtins.h has no place for the fault: {old}")
        tail = tail.replace(old, new, 1)
    return head + found + tail


def commas():
    """The block votes are macros of one argument, so a comma needs round brackets. CUDA's functions take it as it is."""
    for op in ("or", "count", "and"):
        for label, call in (("a comma in round brackets", "((pick<1, 2>(x)))"), ("a comma without them", "(pick<1, 2>(x))")):
            source = (f"#define CUDA_EMU_ENABLE_SYNCTHREADS_{op.upper()}\n#include \"cuda_builtins.h\"\n"
                      f"template <int A, int B> int pick(int x) {{ return x ? A : B; }}\nint f(int x) {{ return __syncthreads_{op}{call}; }}\n")
            r = subprocess.run(["g++", *FLAGS, *PATHS, "-fsyntax-only", "-x", "c++", "-"], input=source, capture_output=True, text=True, timeout=120)
            refused = r.returncode == 1 and f'macro "__syncthreads_{op}" passed 2 arguments, but takes just 1' in r.stderr
            if not refused if "without" in label else r.returncode:
                raise SystemExit(f"__syncthreads_{op}, {label}: {r}")
            print("ok", f"__syncthreads_{op},", label, flush=True)


def hosts(folder):
    good = (CORE / "cuda_builtins.h").read_text()
    texts = {name: changed(good, *fault[:2]) for name, fault in FAULTS.items()}
    objects = []
    for name in ("api", "cuda_emu"):
        objects.append(folder / f"{name}.o")
        subprocess.run(["g++", *FLAGS, *PATHS, "-c", CORE / f"{name}.cpp", "-o", objects[-1]], check=True, timeout=300)
    program = folder / "hosts"
    for name, votes, types in [("the header as it is", VOTES, TYPES)] + [(n, *f[2:]) for n, f in FAULTS.items()]:
        (folder / "cuda_builtins.h").write_text(texts.get(name, good))
        subprocess.run(["g++", f"-I{folder}", *FLAGS, *PATHS, Path(__file__).with_name("hosts.cpp"), *objects, "-o", program], check=True, timeout=300)
        for mode, want, clean in (("hosts", votes + CONTROLS, VOTES + CONTROLS), ("types", types, TYPES)):
            r = subprocess.run([program, mode], capture_output=True, text=True, timeout=120)
            if (r.returncode, r.stdout, r.stderr) != (int(want != clean), want, ""):
                raise SystemExit(f"{name}, {mode}: {r.returncode}\n{r.stdout}{r.stderr}\nnot\n{want}")
        print("ok", name, flush=True)


if __name__ == "__main__":
    commas()
    with tempfile.TemporaryDirectory() as temp:
        hosts(Path(temp))
