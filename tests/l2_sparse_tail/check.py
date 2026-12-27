# SPDX-License-Identifier: Apache-2.0
"""Run only the synthetic sparse-W2 tail check. Usage: check.py SPARKPLUG_ROOT"""
import hashlib
import os
from pathlib import Path
import resource
import shlex
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
MID, WIDTH, SLOTS = 256, 800, 72
CODES = MID * WIDTH // 2
STRIDE = CODES + MID // 32 * WIDTH
TAIL = (SLOTS - 1) * WIDTH
GUARD = b"\xa5" * 64


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stage(root, folder):
    sources = {}
    for line in (HERE / "consumer.sha256").read_text().splitlines():
        want, name = line.split()
        path = root / "crates/sparkplug-cuda" / name
        if not path.is_file() or sha(data := path.read_bytes()) != want:
            sys.exit("invalid source " + name)
        sources[path.name] = data.splitlines(keepends=True)
    for name, data in [("helpers.inc", sources["common.cuh"][31] + sources["k08_emu_common.h"][47]),
                       ("sparse.inc", b"".join(sources["l2_sparse_w2.cu"][57:263]))]:
        (folder / name).write_bytes(data)
        print(name, sha(data))


def fixture():
    # Only expert 7 and slot 71 are populated. Active rows 0,1,3,...,255.
    codes = bytearray(CODES)
    for i in range(MID):
        for j in range(WIDTH):
            codes[(i * WIDTH + j) // 2] |= (1 + (i * 3 + j * 5) % 7) << (4 * (j % 2))
    scales = bytes(127 + (g + j) % 3 for g in range(8) for j in range(WIDTH))
    h = [0x4000 if i == 0 else 0x3c00 if i % 2 else 0x8000 if i % 4 else 0 for i in range(MID)]
    return bytes(7 * STRIDE) + codes + scales + bytes(2 * (SLOTS - 1) * MID) + struct.pack("<256H", *h)


def oracle(data):
    # Integer half-units. The route multiplier 1/4 and the final factor 4 cancel exactly.
    rec = data[7 * STRIDE:8 * STRIDE]
    h = struct.unpack("<256H", data[-512:])
    row = []
    for col in range(WIDTH):
        units = 0
        for i, bits in enumerate(h):
            factor = {0: 0, 0x8000: 0, 0x3c00: 1, 0x4000: 2}[bits]
            byte = rec[i * 400 + col // 2]
            code = byte // 16 if col % 2 else byte % 16
            value = (0, 1, 2, 3, 4, 6, 8, 12)[code % 8] * (-1 if code >= 8 else 1)
            scale = 1 << (rec[CODES + (i // 32) * WIDTH + col] - 127)
            units += value * factor * scale
        row.append(units / 2)
    return bytes(TAIL * 4) + struct.pack("<800f", *row)


def main():
    if len(sys.argv) != 2 or sys.byteorder != "little" or not sys.platform.startswith("linux"):
        sys.exit(__doc__)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="sparse-tail-") as directory:
        folder = Path(directory)
        stage(Path(sys.argv[1]), folder)
        data = fixture()
        clean = oracle(data)
        changed = bytearray(data)
        changed[7 * STRIDE + CODES - 1] ^= 0x80  # sign of (255,799), the fifth round
        flipped = oracle(changed)
        warp = bytearray(clean)
        for start in (32, 288, 544):
            off = 4 * (TAIL + start)
            warp[off:off + 224 * 4] = bytes(224 * 4)
        print("input", sha(data), "changed", sha(changed), "expected", sha(clean), "tail", clean[-4:].hex())
        for label, wrong in [("warp", warp), ("sign", flipped)]:
            print("predicted", label, sha(wrong), "tail", wrong[-4:].hex(), flush=True)
        exe = folder / "tail"
        cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wno-unknown-pragmas", "-ffp-contract=off",
               "-fno-strict-aliasing", "-fno-extern-tls-init", "-U_FORTIFY_SOURCE",
               "-fsanitize=alignment", "-fno-sanitize-recover=alignment",
               f"-I{folder}", f"-I{CORE}", f"-I{CORE / 'include'}",
               HERE / "probe.cpp", CORE / "cuda_emu.cpp", "-o", exe]
        print(shlex.join(map(str, cmd)), flush=True)
        subprocess.run(cmd, check=True, timeout=60)
        print("binary", sha(exe.read_bytes()))

        def run(mode, order, payload, expected, difference=(), refusal=None):
            env = dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=order)
            r = subprocess.run([exe, mode], input=payload, capture_output=True, timeout=20, env=env)
            if refusal:
                if r.returncode != -signal.SIGABRT or r.stdout or not r.stderr.startswith(b"cuda_emu: " + refusal):
                    sys.exit(f"unexpected refusal {mode} {r.returncode} {r.stderr!r}")
                print(mode, order, r.returncode, r.stderr.decode().strip())
                return
            if r.returncode or r.stderr or r.stdout != GUARD + expected + GUARD:
                sys.exit(f"unexpected {mode} {order} {r.returncode} {r.stderr!r} {sha(r.stdout)}")
            out = r.stdout[64:-64]
            bad = [i for i in range(SLOTS * WIDTH) if out[4*i:4*i+4] != clean[4*i:4*i+4]]
            if bad != list(difference):
                sys.exit(f"incorrect fault map {mode} {bad[:3]}")
            print(mode, order, r.returncode, sha(out), "mismatched words", len(bad), "first", bad[:1])

        for order in ("ascending", "descending", "seeded:17"):
            run("real", order, data, clean)
        run("real", "ascending", changed, flipped, [TAIL + 799])
        run("warp", "ascending", data, warp, [TAIL + j for j in range(768) if j % 256 >= 32])
        run("warp", "descending", data, clean)
        run("short-shared", "ascending", data, None, refusal=b"the test's shared region is too small")
        run("short-weights", "ascending", data, None, refusal=b"an __ldg of what is no weight:")
        print("PASS synthetic sparse W2 kernel body only")


if __name__ == "__main__":
    main()
