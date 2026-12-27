# SPDX-License-Identifier: Apache-2.0
"""K03 INT4 decode, two rounding boundaries, no changes to Sparkplug."""
import hashlib
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from k03_batch_prefetch.check import COMMIT, CRATE, ROOT, SOURCES, Wrong, closure, need

PIN = "daa208b9142bcdd594e85aae89a371ba24d63e94"
FLAGS = "-std=c++17 -O2 -Wno-attributes -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off".split()
# Group 0 code, group 1 code, group 1 zero point, common scale numerator / 128.
# Rows 0..3 isolate inner, outer, both and neither. Rotate across low/high outputs.
ROWS = [(0, 5, 5, 128), (1, 0, 1, 129), (3, 2, 5, 129), (2, 0, 2, 128),
        (0, 0, 0, 128), (15, 0, 15, 255), (0, 15, 0, 255), (7, 4, 11, 177),
        (3, 2, 5, 129), (2, 0, 2, 128), (0, 5, 5, 128), (1, 0, 1, 129),
        (5, 2, 7, 201), (9, 0, 9, 131), (1, 8, 9, 193), (2, 13, 15, 159)]


def rn(n):
    """Round a signed integer times any fixed power of two to 24 significand bits."""
    unit = 1 << max(0, abs(n).bit_length() - 24)
    q, rem = divmod(n, unit)
    return (q + (2 * rem > unit or (2 * rem == unit and q % 2))) * unit


def oracle(row, sign, inner, outer):
    prior, code, zero, numerator = row
    # In units of 2^-12 each nonzero dot product is one code times 1024.
    base = 1024 << 12
    product = zero * (base + sign)
    corrected = rn(code * base - (product if inner else rn(product)))
    # Units of 2^-19 after multiplication by numerator / 128.
    scaled = corrected * numerator
    total = rn(prior * base * numerator + (scaled if outer else rn(scaled)))
    # The result already has <=24 significant bits. Only encode it here.
    return struct.unpack("<I", struct.pack("<f", total / (1 << 19)))[0]


def run(*cmd, data=None):
    return subprocess.run(cmd, input=data, capture_output=True, timeout=120)


def build(repo, out):
    need(COMMIT == PIN and len(SOURCES) == 9, "consumer manifest drift")
    consumer = out / "consumer"
    for path, digest in SOURCES.items():
        blob = run("git", "--no-replace-objects", "-C", repo, "cat-file", "blob", f"{PIN}:{path}")
        need(blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == digest, f"source drift: {path}")
        (consumer / path).parent.mkdir(parents=True, exist_ok=True)
        (consumer / path).write_bytes(blob.stdout)
    crate = consumer / CRATE
    paths = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", crate / "kernels", crate / "include", crate / "shim")
    wrapper = HERE.parent / "k03_primitives/kernel.cpp"
    objects = []
    for name, source, defines in (
        ("probe", HERE / "probe.cpp", []),
        ("batch", wrapper, ["-DBATCH", '-DSOURCE="k03_batch.cu"', "-DREGION=batch_region"]),
        ("fp8", wrapper, ["-DFP8", '-DSOURCE="k04_fp8.cu"', "-DREGION=fp8_region"]),
        ("runtime", ROOT / "adapters/sparkplug/runtime.cpp", []),
        ("emu", ROOT / "emu/cuda_emu.cpp", []),
        ("api", ROOT / "emu/api.cpp", []),
    ):
        obj = out / f"{name}.o"
        r = run("g++", *FLAGS, *(f"-I{p}" for p in paths), *defines, "-MD", "-MF", obj.with_suffix(".d"), "-c", source, "-o", obj)
        need(r.returncode == 0, r.stderr.decode())
        objects.append(obj)
    deps = [obj.with_suffix(".d") for obj in objects]
    closure(deps, consumer)
    # Negative control on disposable evidence only. Leave the kernel bytes alone.
    source = f"{CRATE}/kernels/k03_linear.cu"
    bad = out / "missing-linear.d"
    tokens = deps[0].read_text().replace("\\\n", " ").split()
    tokens.remove(str(consumer / source))
    bad.write_text(" ".join(tokens))
    try:
        closure([bad, *deps[1:]], consumer)
    except Wrong as why:
        need(str(why).endswith(str([source])), str(why))
    else:
        raise Wrong("dependency record missing the production kernel accepted")
    print("ok 9 pinned sources and missing-kernel control")
    exe = out / "decode"
    r = run("g++", "-Wl,--no-undefined", *objects, "-o", exe)
    need(r.returncode == 0, r.stderr.decode())
    return exe


def check(exe):
    data = bytes(v for row in ROWS for v in row)
    r = run(exe, data=data)
    need(r.returncode == 0 and not r.stderr and len(r.stdout) == 32 * 16, f"decode exit {r.returncode}: {r.stderr}")
    counts = [0, 0, 0]
    print("m r kernel/off outer-only inner-only nested")
    for i, got in enumerate(struct.iter_unpack("<4I", r.stdout)):
        m, col = divmod(i, 16)
        expected = tuple(oracle(ROWS[col], 1 - 2*m, inner, outer) for inner in (False, True) for outer in (False, True))
        need(got == expected, f"row {m} column {col}: expected {expected}, got {got}")
        print(m, col, *(f"{v:08x}" for v in got))
        for j in range(3):
            counts[j] += got[j] != got[3]
        if col in (2, 8):
            need(len(set(got)) == 4, "failed to distinguish both rounding sites")
    need(counts == [24, 12, 20], f"unexpected mismatch counts: {counts}")
    print("ok 32 kernel + 96 companion words, mismatches vs nested (off/outer/inner)", counts)
    for i, invalid in enumerate((16, 16, 16, 127)):
        bad = data[:i] + bytes([invalid]) + data[i+1:]
        r = run(exe, data=bad)
        need(r.returncode == 4 and not r.stdout, f"accepted field {i}")
    for args, payload, code in (([], data[:-1], 3), ([], data + b"x", 3), (["upward"], data, 2)):
        r = run(exe, *args, data=payload)
        need(r.returncode == code and not r.stdout, f"refusal {args} length {len(payload)}: {r.returncode}")
    r = run(exe, "other-split", data=data)
    need(r.returncode == -signal.SIGABRT and not r.stdout and
         r.stderr.startswith(b"cuda_emu: unexpected K03 decode route ("), f"other split: {r.returncode} {r.stderr}")
    print("ok 4 field, 2 framing, 1 rounding-mode and 1 route refusals")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.byteorder != "little":
        sys.exit("usage on little-endian Linux: check.py SPARKPLUG_GIT_REPOSITORY")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        with tempfile.TemporaryDirectory(prefix="k03-decode-") as tmp:
            check(build(Path(sys.argv[1]).resolve(strict=True), Path(tmp).resolve()))
    except Wrong as why:
        sys.exit(f"FAIL {why}")
