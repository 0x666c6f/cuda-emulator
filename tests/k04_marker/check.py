# SPDX-License-Identifier: Apache-2.0
"""Manual K04 nonfinite marker check. See README.md for the finite-only BF16 limit."""
import hashlib
from pathlib import Path
import resource
import runpy
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SLABS = HERE.parent / "k04_slabs"
N, K, ROWS = 400, 352, 30
STRIDE = {"int4": 3328, "mxfp8": 5888, "bf16": 0}
ORDERS = [(1, "ascending"), (17, "descending")]
SOURCES = {
    "sparkplug-cuda/tests/prefill.rs": "74e147767d78783c6d18113f6c89ee457a06386e6481c2b10ab1b2349dd9f8ef",
    "sparkplug-core/src/layouts.rs": "c21d8f499a902f9ad15c0f77db5134dfc5bc51009ea89429da733742dbd07f87",
    "sparkplug-format/src/formats/int4.rs": "6f5274423eae55454687a7b98591830ac48fd857c0e179f395c1f13388212adc",
    "sparkplug-format/src/formats/mxfp8.rs": "1e2bbabbebd1cb8b5eedcefb9ae94d8180dfcc2300e8785292f16512ccedb94e",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, want):
    data = path.read_bytes()
    require(digest(data) == want, f"source changed: {path}")
    return data


# Import only the pinned test utilities. Neither the slab cases nor their driver run.
pinned(SLABS / "check.py", "774fb5d09c5dcf60a44185ef6e46d3645dc500b40f19736809075e2a5d1d8570")
base = runpy.run_path(str(SLABS / "check.py"))


def edit(text, old, new):
    require(text.count(old) == 1, old)
    return text.replace(old, new)


def probe():
    """Adapt only the temporary CPU harness. The positive kernel stays byte-identical."""
    s = pinned(SLABS / "probe.cpp", "f2b37c87f6112c52efcc0256537814c94f362f430316885bf293a172ab8a667f").decode()
    s = edit(s, "a.w.format = SPK_FMT_INT4G32_T16,", """
  if (c.n != 400 || c.k != 352 || c.rows != 30) return 2;
  switch (c.stride) {
    case 3328:
      a.w.format = SPK_FMT_INT4G32_T16;
      a.w.sub_offsets[1] = 2816;
      a.w.sub_offsets[2] = 3168;
      break;
    case 5888:
      a.w.format = SPK_FMT_MXFP8_T16;
      a.w.sub_offsets[1] = 5632;
      break;
    case 0: a.w.format = SPK_FMT_RAW_BF16; break;
    default: return 2;
  }
  """)
    # Observe the low half of A0 before passing every bit to the unmodified finite-only operation.
    return edit(s, "emu::mma_exact::mma_bf16_acc(c, a, b0, b1)",
                '((a[0] & 65535u) == 0x7fc0u ? fprintf(stderr, "qNaN A0.lo cta-y=%u tid=%u\\n", '
                'blockIdx.y, threadIdx.x) : 0), emu::mma_exact::mma_bf16_acc(c, a, b0, b1)')


def activation(r):
    return (r + 1) * (-1 if r % 2 else 1)


def sent(fmt, channel, off=0):
    # Uniform unit weights. A BF16 finite witness doubles just one of 352 weights.
    stride = STRIDE[fmt]
    g = K // 32
    if fmt == "int4":
        tile = bytes([0x11]) * (256 * g) + b"\x80\x3f" * (16 * g) + bytes(8 * g)
        weights = bytearray(tile.ljust(stride, b"\0") * (N // 16))
    elif fmt == "mxfp8":
        tile = bytes([0x38]) * (512 * g) + bytes([127]) * (16 * g)
        weights = bytearray(tile.ljust(stride, b"\0") * (N // 16))
    else:
        weights = bytearray(b"\x80\x3f" * (N * K))
    if channel:
        t, j = divmod(abs(channel), 16)
        if fmt == "int4":
            struct.pack_into("<H", weights, t * stride + 256 * g + 64 + 2 * j, 0x7f80)
        elif fmt == "mxfp8":
            weights[t * stride + 512 * g + 32 + j] = 255
        else:
            struct.pack_into("<H", weights, (abs(channel) * K + 70) * 2, 0x7fc0 if channel > 0 else 0x4000)
    x = b"".join(struct.pack("<H", base["bf16"](activation(r))) * K for r in range(ROWS))
    memory = bytearray(b"\xa5" * 2048)
    at = []
    for buf in (weights, x, bytes(2 * N * ROWS), b"\xa5" * (4 * N * ROWS)):
        at.append(len(memory))
        memory.extend(buf)
        memory.extend(b"\xa5" * (2048 + (-len(buf) % 128)))
    at[3] += off
    return struct.pack("<4q2Q4I", *at, stride, len(weights), N, K, ROWS, len(memory)) + memory


def oracle(fmt, channel):
    # Classification from the logical column alone. Bypass no MMA refusal.
    out = bytearray()
    for r in range(ROWS):
        for j in range(N):
            if channel > 0 and j == channel:
                require(fmt != "bf16", "no nonfinite BF16 result")
                bits = (0xff800000 if r % 2 else 0x7f800000) if fmt == "int4" else 0x7fc00000
                out.extend(struct.pack("<I", bits))
            else:
                extra = int(channel < 0 and j == -channel)
                out.extend(struct.pack("<f", activation(r) * (K + extra)))
    return bytes(out)


def check(program, fmt, ch, seed, order, fault=False):
    data = sent(fmt, ch)
    if fmt == "bf16" and ch > 0:
        run = base["execute"](program, seed, order, data)
        tid = 2 * 32 + (ch - 32) * 4 + 3  # tile 2, K=70 in the low half of pair 3
        prefix = f"qNaN A0.lo cta-y=0 tid={tid}\ncuda_emu: nonfinite operand in exact mma (block 0.0.0,".encode()
        require(run.returncode == -signal.SIGABRT and run.stderr.startswith(prefix) and not run.stdout, run.stderr[:500])
        print("refused", ch, order, run.stderr.decode().strip().replace("\n", " | "))
        return None

    status, msg, seen, blocks, _, memory = base["launch"](program, seed, order, data)
    require((status, msg, seen) == (0, "", [1, 1, 2, 1, 512, 79872, 1]), (status, msg, seen))
    require(blocks == ((0, 1) if order == "ascending" else (1, 0)), blocks)
    start = struct.unpack_from("<q", data, 24)[0]
    end = start + N * ROWS * 4
    require(memory[:start] == data[64:64 + start] and memory[end:] == data[64 + end:], "guard or input changed")
    raw = memory[start:end]
    canonical = bytearray(raw)
    for i, (u,) in enumerate(struct.iter_unpack("<I", raw)):
        if (u & 0x7fffffff) > 0x7f800000:  # no NaN sign or payload claim
            struct.pack_into("<I", canonical, 4 * i, 0x7fc00000)
    target = (1 if ch > 0 else -1) * (abs(ch) ^ 2) if fault else ch
    require(canonical == oracle(fmt, target), f"{fmt} {ch} {order} fault={fault}: wrong output")
    print("fault" if fault else "base", fmt, ch, order, "raw", digest(raw))
    return [v[0] for v in struct.iter_unpack("<I", canonical)]


def differences(a, b):
    return {i for i, (x, y) in enumerate(zip(a, b)) if x != y}


def positions(*columns):
    return {r * N + col for r in range(ROWS) for col in columns}


def exercise(program, mutant):
    for fmt in STRIDE:
        data = sent(fmt, 0, 4)
        status, msg, seen, _, _, memory = base["launch"](program, 1, "ascending", data)
        require(status == 4 and not seen[0] and "8-byte aligned" in msg and memory == data[64:], "misaligned Y")
        bf = fmt == "bf16"
        for seed, order in ORDERS:
            clean = check(program, fmt, 0, seed, order)
            pair = []
            for ch in (37, 38):
                v = check(program, fmt, ch, seed, order)
                if bf:
                    require(v is None, "BF16 must stop")
                    v = check(program, fmt, -ch, seed, order)
                require(differences(clean, v) == positions(ch), "erased marker")
                pair.append(v)
            require(differences(*pair) == positions(37, 38), "move 37 -> 38")
            if not bf:
                for ch, v in zip((37, 38), pair):
                    require({i for i, bits in enumerate(v) if (bits & 0x7fffffff) >= 0x7f800000} == positions(ch), "mask")
            moved = check(mutant, fmt, -37 if bf else 37, seed, order, True)
            require(differences(pair[0], moved) == positions(37, 39), "wrong fault fingerprint")
        what = "qNaN entered A0.lo at tids 87/91 and MMA refused, finite witness only" if bf else "30 nonfinite per marker"
        print(f"{fmt}: {what}, each order 60 changed cells, faulty store 37 -> 39 also 60, misalignment refused")


def main(root, freeze):
    for key, sha in SOURCES.items():
        pinned(root / "crates" / key, sha)
    with tempfile.TemporaryDirectory(prefix="k04-marker-") as work:
        tmp = Path(work)
        src = tmp / "cuda"
        base["stage"](root, src)
        path = tmp / "probe.cpp"
        path.write_text(probe())
        bad = tmp / "fault"
        base["stage"](root, bad)
        kernel = bad / base["KERNEL"]
        kernel.write_text(edit(kernel.read_text(), "at + (r_lo & 6u));", "at + ((r_lo & 6u) ^ 2u));"))
        inputs, answers = hashlib.sha256(), hashlib.sha256()
        for fmt in STRIDE:
            for ch in ([0, 37, 38, -37, -38] if fmt == "bf16" else [0, 37, 38]):
                inputs.update(sent(fmt, ch))
                if fmt != "bf16" or ch <= 0:
                    answers.update(oracle(fmt, ch))
            inputs.update(sent(fmt, 0, 4))
            answers.update(oracle(fmt, -39 if fmt == "bf16" else 39))
        print("inputs", inputs.hexdigest(), "expected (NaNs normalized)", answers.hexdigest())
        print("probe", digest(path.read_bytes()), "fault", digest(kernel.read_bytes()), flush=True)
        require(inputs.hexdigest() == "16691e18b86ca0d60ff14d7c3d664fddb6c606744ede77d7f02307c9aff0977b", "input drift")
        require(answers.hexdigest() == "070910810a04422199489e34929ba813bc6424ad1bcb0f8cfc720aac159a71bd", "oracle drift")
        if freeze:
            return
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        units = [base["EMU"] / u for u in base["UNITS"].values()]
        for folder in (src, bad):
            cmd = [*base["FLAGS"], *(f"-I{folder / x}" for x in ("kernels", "shim", "include")),
                   str(path), *map(str, units), "-o", str(folder / "run")]
            print("build:", *cmd, flush=True)
            subprocess.run(cmd, check=True, timeout=180)
        exercise(src / "run", bad / "run")
        print("PASS: synthetic CPU only. No BF16 nonfinite output, device parity or production coverage.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--freeze"):
        sys.exit("usage: python3 -IB tests/k04_marker/check.py SPARKPLUG_ROOT [--freeze]")
    main(Path(sys.argv[1]).resolve(), len(sys.argv) == 3)
