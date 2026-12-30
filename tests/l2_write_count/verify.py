# SPDX-License-Identifier: Apache-2.0
"""Check every synthetic output and write count, including invisible errors."""

import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
WORDS = 57600
SIZE = 4 * WORDS
CLEAN = bytearray(SIZE)
struct.pack_into("<II", CLEAN, 230268, 0x3f800000, 0x40000000)
struct.pack_into("<I", CLEAN, 230396, 0xc1380000)
LAST = WORDS - 1
ROW = WORDS - 800
# The first warp protects 32 words in each tile. The tail has no other words.
OVERLAP = [ROW + j for start in (32, 288, 544) for j in range(start, start + 224)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def expected(mode, layout, seed):
    data = CLEAN.copy()
    counts = [1] * WORDS
    if mode == "warp":
        for i in OVERLAP:
            counts[i] = 2
        if layout == "normal":
            struct.pack_into("<I", data, 230268, 0)
    elif mode == "repeat":
        counts[LAST] = 2
    elif mode == "omit":
        counts[LAST] = 0
        data[-4:] = bytes(4)
    elif mode == "balanced":
        i = ROW + {17: 786, 103: 785}[seed]
        counts[i:i + 2] = [2, 0]
    elif mode != "clean":
        raise ValueError(mode)
    return data, struct.pack("<57600I", *counts)


def compare(label, kind, wanted, seen):
    if seen != wanted:
        offset = next(i for i, (a, b) in enumerate(zip(wanted, seen)) if a != b)
        word = offset // 4
        raise SystemExit(f"{label} {kind} word {word} byte {offset}: "
                         f"expected {wanted[offset]:02x}, got {seen[offset]:02x}")


def check(exe, mode, layout, seed):
    label = f"{mode} {layout} {seed}"
    want, ledger = expected(mode, layout, seed)
    result = subprocess.run([exe, mode, layout, str(seed)], capture_output=True, timeout=15)
    if result.returncode != int(mode != "clean") or result.stderr or len(result.stdout) != 2 * SIZE:
        raise SystemExit(f"{label}: exit {result.returncode}, bytes {len(result.stdout)}, {result.stderr!r}")
    data, raw = result.stdout[:SIZE], result.stdout[SIZE:]
    compare(label, "counts", ledger, raw)
    compare(label, "output", want, data)
    counts = struct.unpack("<57600I", raw)
    bad = [i for i, n in enumerate(counts) if n != 1]
    print(label, "exit", result.returncode, "writes", sum(counts), "doubles", counts.count(2),
          "missing", counts.count(0), "first_bad_word", bad[0] if bad else "-",
          "bytes_match", data == CLEAN, "output", sha(data), "counts", sha(raw))


def verify(exe):
    if sha(CLEAN) != "fe9cf2acb3cfa7dea8b0dc10df481f7dc4ee60308f10677aff779d89f48f4dec":
        raise SystemExit("fixture changed")
    for seed in (17, 103):
        for layout in ("normal", "flipped"):
            for mode in ("clean", "warp", "repeat", "omit", "balanced"):
                check(exe, mode, layout, seed)
    for args, reason in [
        ([], "arguments"),
        (["other", "normal", "17"], "mode"),
        (["clean", "other", "17"], "layout"),
        (["clean", "normal", "17x"], "seed"),
        (["unaligned", "normal", "17"], "unaligned word"),
        (["past", "normal", "17"], "outside output"),
        (["huge", "normal", "17"], "outside output"),
        (["overflow", "normal", "17"], "count overflow"),
    ]:
        r = subprocess.run([exe, *args], capture_output=True, timeout=5)
        if r.returncode != 2 or r.stdout or r.stderr != f"refused: {reason}\n".encode():
            raise SystemExit(f"{args}: unexpected refusal, exit {r.returncode}, {r.stderr!r}")
        print("refused", args, reason)
    print("PASS 4 controls, 16 detected faults, 8 exact refusals (synthetic CPU only)")


if __name__ == "__main__":
    os.environ.pop("CUDA_EMU_BLOCK_ORDER", None)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "write_count"
        if sys.argv[1:]:  # already built, by CMake
            binary = Path(sys.argv[1]).resolve(strict=True)
        else:
            cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-strict-aliasing",
                   "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", f"-I{CORE}",
                   f"-I{CORE / 'include'}", HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
                   "-o", binary]
            print(*cmd, flush=True)
            subprocess.run(cmd, check=True, timeout=60)
        print("binary", sha(binary.read_bytes()))
        verify(binary)
