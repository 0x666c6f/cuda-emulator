# SPDX-License-Identifier: Apache-2.0
"""Build and run just the two host gates from pinned, read-only consumer blobs."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMIT = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"


def read(repo, path, expected):
    data = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{COMMIT}:crates/sparkplug-{path}"],
        timeout=10,
    )
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
        raise ValueError(f"unexpected blob for {path}")
    return data.decode("utf-8")


def lines(source, first, last):
    # Inclusive, one-based ranges only on pinned sources.
    return "".join(source.splitlines(keepends=True)[first - 1:last])


def prepare(repo, tmp):
    test = read(repo, "cuda/tests/columns.rs", "c91a03b176410d664586b10390c896553d3a6982")
    backend = read(repo, "core/src/backend.rs", "d63c5b9aa4371b57a36fee5c808bfcc331273d9c")
    formats = read(repo, "core/src/weights.rs", "49d5d578327ca3db425cca63e47cd6c0df8cf2bf")
    device = read(repo, "cuda/src/device.rs", "8227ecd9b9fc67d6976c9759db02329796a08bfb")
    kernel = read(repo, "cuda/kernels/k08_columns.cu", "19a4ad2b58c6cdf9a63620913601e81eb3d139cc")
    for path, blob in [
        ("include/sparkplug_cuda.h", "53dc3b5d568a7fd207349b98ce138fe1fef57589"),
        ("include/sparkplug_columns.h", "1c4a81fc8d6e118b6bf6b0858bb6c8a90b10b26b"),
        ("shim/rt_internal.h", "d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0"),
    ]:
        (tmp / Path(path).name).write_text(read(repo, "cuda/" + path, blob), encoding="utf-8")

    # Retain both input loops, replacing just their assertions with observation calls.
    rust = (
        lines(backend, 16, 16) + lines(backend, 174, 191) + lines(backend, 212, 212)
        + lines(backend, 216, 227) + lines(formats, 231, 257)
        + lines(test, 21, 23) + lines(test, 27, 27) + lines(test, 31, 32)
        + "impl Backend {\n" + lines(device, 528, 537) + "}\n"
        + "fn cases(columns: SpkWeight, mut visit: impl FnMut(SpkWeight, usize)) {\n"
        + lines(test, 395, 400) + "visit(other, W2);\n"
        + lines(test, 402, 404) + "visit(w, room);\n"
        + lines(test, 406, 406) + "visit(plain, W2); visit(plain, W2 - 2);\n}\n"
    )
    (tmp / "consumer.rs").write_text(rust, encoding="utf-8")

    adapter = (ROOT / "adapters/sparkplug/runtime.cpp").read_text(encoding="utf-8")
    # Use the adapter's error formatter without pulling in launch support.
    start = adapter.index("SpkStatus spk_fail(")
    fail = adapter[start:adapter.index("\n}", start) + 2]
    prefix = lines(kernel, 772, 778) + "  return SPK_OK; // guard passed, stop here\n}\n"
    boundary = "image_bytes >= kW2"
    if prefix.count(boundary) != 1:
        raise ValueError("ambiguous image bound")
    normal = prefix.replace("spk_rt_w2_columns(", "normal_guard(", 1)
    mutant = normal.replace("normal_guard(", "weak_guard(", 1).replace(boundary, boundary + " - 1u")
    (tmp / "guards.inc").write_text(fail + "\n" + lines(kernel, 42, 44) + normal + mutant, encoding="utf-8")


def main(repo):
    with tempfile.TemporaryDirectory(prefix="columns-") as directory:
        tmp = Path(directory)
        prepare(repo, tmp)
        obj = tmp / "guard.o"
        exe = tmp / "probe"
        subprocess.run([
            "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", tmp,
            "-I", ROOT / "emu/include", "-c", HERE / "guard.cpp", "-o", obj,
        ], check=True, timeout=30)
        # Let rustc place the native input before libc, including its as-needed loader.
        subprocess.run(["ar", "rcs", tmp / "libcolumns_guard.a", obj], check=True, timeout=10)
        (tmp / "probe.rs").write_bytes((HERE / "probe.rs").read_bytes())
        subprocess.run([
            "rustc", "--edition=2021", "-Dwarnings", "-Ccodegen-units=1",
            "-L", f"native={tmp}", "-l", "static=columns_guard",
            tmp / "probe.rs", "-o", exe,
        ], check=True, timeout=45)
        subprocess.run([exe], check=True, timeout=5)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check.py SPARKPLUG_GIT_REPOSITORY")
    main(sys.argv[1])
