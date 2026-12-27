# SPDX-License-Identifier: Apache-2.0 AND MIT
# MXFP4-S2 layout derived from spark.cu, Copyright (c) 2026 André Ginja. See NOTICE.
"""CPU storage bodies only. No stream or installation emulation."""
from hashlib import sha256
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
PIN = "daa208b9142bcdd594e85aae89a371ba24d63e94"
PINS = {
    "kernels/k08_s2.cu": "d3c2899e434786970a2ae1a4c06a1976f0f55d02200916343f4c347c6e8d9d2b",
    "kernels/k08_s2.cuh": "70619919fdf21a4d19cebfbb2a0f1a2521642ea71b10070fef78b817187a5081",
    "kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "kernels/spk_l2hint.cuh": "4a27605c20cb81b43ee5a03ca976e5394c8f9d37631fd6d00c53e0de7b038e35",
    "shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    "include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
}
PLANE, RECORD = 98304, 3342336


def fixture(middle):
    # Odd multiplier permutes all 4096 rows. Far ranks cross word and warp boundaries.
    data = bytearray([0x69]) * (3 * RECORD)
    image = bytearray(3 * PLANE)
    for expert, count in enumerate([3, middle, 1]):
        start, dst = expert * RECORD, expert * PLANE
        rank = 0
        for row in range(4096):
            lo = 100 + (row + expert) % 17
            exps = bytearray(lo + (g + row) % 4 for g in range(24))
            if (row * 73 + 19) % 4096 < count:
                exps[-1] = lo + 4
                word = (1 << 56) | rank
                if rank < 1674:
                    pos = dst + 58112 + rank * 24
                    image[pos:pos+24] = exps
                rank += 1
            else:
                word = lo + sum((v - lo) << (8 + 2*g) for g, v in enumerate(exps))
            off = start + 1572864 + row * 24
            data[off:off+24] = exps
            struct.pack_into("<Q", image, dst + row * 8, word)
        if rank != count:
            sys.exit("invalid W1 fixture")
        for row in range(768):
            lo = 90 + (row + expert) % 13
            exps = bytearray(lo + (g + g // 32 + row) % 4 for g in range(128))
            if row == 0:
                exps[:] = bytes([255]) * 128
            elif row == 767:
                exps[0] = lo + 7
            off = start + 3244032 + row * 128
            data[off:off+128] = exps
            image[dst + 32768 + row] = 255 if row in (0, 767) else lo
            if row not in (0, 767):
                for g, v in enumerate(exps):
                    image[dst + 33536 + 32*row + g%32] |= (v-lo) << (2*(g//32))
    return data, image


def main(root, build):
    if sys.byteorder != "little" or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip() != PIN:
        sys.exit("requires little endian and pinned Sparkplug HEAD")
    build.mkdir()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for name, digest in PINS.items():
        raw = (root / "crates/sparkplug-cuda" / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            sys.exit("source mismatch: " + name)
        dest = build / name
        dest.parent.mkdir(exist_ok=True)
        if name.endswith(".cu"):
            # PackP, kFarWords and both complete function bodies, no launcher.
            (build / "storage.inc").write_bytes(b"".join(raw.splitlines(keepends=True)[407:519]))
        else:
            dest.write_bytes(raw)

    flags = ["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
             "-fno-extern-tls-init", "-ffp-contract=off", "-I.", "-Ikernels", "-Iinclude",
             "-I" + str(CORE), "-I" + str(CORE / "include")]
    subprocess.run(flags + ["-c", str(CORE / "cuda_emu.cpp"), "-o", "core.o"], cwd=build, check=True)
    link = [str(HERE / "s2.cpp"), "core.o", "-o"]
    subprocess.run(flags + link + ["storage"], cwd=build, check=True)
    for mode in ("wrong", "short"):
        red = subprocess.run(["./storage", mode], cwd=build, capture_output=True, timeout=10)
        if red.returncode != -signal.SIGABRT or b"cuda_emu: wrong S2 shared region" not in red.stderr:
            sys.exit("missed binding refusal: " + mode)
        print("refused", mode)

    def run(exe, order, mode, data):
        proc = subprocess.run(["./" + exe, mode], input=data, cwd=build, capture_output=True,
                              env=dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order), timeout=30)
        if proc.returncode or proc.stderr:
            sys.exit(f"{exe} {order} {mode}: {proc.returncode} {proc.stderr!r}")
        return proc.stdout

    for middle in (1675, 1674):
        data, image = fixture(middle)
        print("fixture", middle, sha256(data).hexdigest())
        counters = struct.pack("<4I", middle + 4, 6, middle, (middle - 1674) * 24)
        expected = counters + image
        for order in ("ascending", "descending", "seeded:17"):
            got = run("storage", order, "normal", data)
            if got != expected:
                sys.exit(f"byte mismatch {middle} {order}: {got[:16].hex()} {sha256(got).hexdigest()}")
            print(middle, order, got[:16].hex(), sha256(got[16:]).hexdigest(), sha256(got).hexdigest())

    # A one-byte change in the overflow area must be detected exactly once.
    flipped = bytearray(expected)
    flipped[12] = 1
    flipped[16 + PLANE + 58112 + 1674*24 - 1] ^= 1
    got = run("storage", "ascending", "flip", data)
    if got != flipped:
        sys.exit("overflow byte control failed")
    print("flip", got[:16].hex(), sha256(got[16:]).hexdigest(), sha256(got).hexdigest())

    # Seed a last-store fault in a private header. Only counter 2 may differ.
    source = (CORE / "cuda_builtins.h").read_bytes()
    expr = b"value > old ? value : old"
    if source.count(expr) != 1:
        sys.exit("ambiguous max mutant")
    (build / "cuda_builtins.h").write_bytes(source.replace(expr, b"value"))
    subprocess.run(flags + link + ["last"], cwd=build, check=True)
    for order, last in [("ascending", 1), ("descending", 3)]:
        got = run("last", order, "normal", data)
        if got == expected or got != struct.pack("<4I", 1678, 6, last, 0) + image:
            sys.exit("unexpected last-store result")
        print("last-store rejected", order, got[:16].hex(), sha256(got).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: s2.py SPARKPLUG_ROOT NEW_BUILD_DIRECTORY")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
