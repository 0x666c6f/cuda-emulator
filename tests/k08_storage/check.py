#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Manual CPU differential for Sparkplug daa208b9. Usage: check.py SPARKPLUG_ROOT"""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUDA = Path("crates/sparkplug-cuda")
SOURCE = CUDA / "kernels/k08_columns.cu"
SPANS = [(36, 36), (42, 59), (670, 759), (772, 804)]
FAULTS = {"code": "records byte=38449986 want=c1 got=d1", "scale": "records byte=40026769 want=72 got=73"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(root, folder):
    for line in (HERE / "consumer.sha256").read_text().splitlines():
        want, name = line.split()
        path = root / name
        data = path.read_bytes() if path.is_file() else b""
        if digest(data) != want:
            sys.exit("INVALID_CASE: " + name)
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    lines = (folder / SOURCE).read_bytes().splitlines(keepends=True)
    with (folder / "storage.inc").open("xb") as out:
        for start, end in SPANS:
            span = b"".join(lines[start - 1:end])
            print(f"{SOURCE}:{start}-{end} {digest(span)}", flush=True)
            out.write(span)


def main():
    if len(sys.argv) != 2 or sys.byteorder != "little" or not sys.platform.startswith("linux"):
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory(prefix="k08-storage-") as tmp:
        folder = Path(tmp)
        stage(Path(sys.argv[1]), folder)
        cuda = folder / CUDA
        flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
                 "-fno-extern-tls-init", "-fsanitize=alignment", "-fno-sanitize-recover=alignment",
                 "-Wall", "-Wno-unknown-pragmas", "-Wno-unused-variable", "-Wno-attributes"]
        includes = [folder, ROOT / "emu", ROOT / "emu/include", cuda / "include", cuda / "kernels", cuda / "shim"]
        binary = folder / "storage"
        cmd = ["g++", *flags, *(f"-I{x}" for x in includes), HERE / "storage.cpp",
               ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp", "-o", binary]
        print(shlex.join(map(str, cmd)), flush=True)
        subprocess.run(cmd, check=True, timeout=120)
        print("binary", digest(binary.read_bytes()), flush=True)
        env = dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER="ascending")
        subprocess.run([binary], check=True, timeout=120, env=env)
        for tag, expected in FAULTS.items():
            run = subprocess.run([binary, tag], capture_output=True, timeout=60, env=env)
            if (run.returncode, run.stdout, run.stderr) != (1, b"", (expected + "\n").encode()):
                sys.exit(f"unexpected {tag} control: {run}")
            print(f"rejected {tag} exit=1 {expected}")
        print("PASS synthetic K08 storage only")


if __name__ == "__main__":
    main()
