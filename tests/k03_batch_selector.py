#!/usr/bin/env python3
"""Portable CPU verification runner and independent multi-format oracle for K03 batch selection
(`MXFP8_T16`, `INT4G32_T16`, and `RAW_BF16`), ODR-safe refusal linking, and fault controls.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import ctypes
import datetime
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MASK32 = 0xFFFF_FFFF
MASK64 = 0xFFFF_FFFF_FFFF_FFFF
WHT_SIGN_MASK = 0x9A3C_51F0_77E2_0B6D
SPK_LINEAR_PARTS_BYTES = 4 * 32 * 16 * 2304  # 4,718,592
K_SMEM_LIMIT = 98_304

STANDALONE_FILES = (
    "tests/k03_batch_selector.h",
    "tests/k03_batch_selector.cpp",
    "tests/k03_batch_selector.py",
    "tests/k03_batch_selector.md",
)

EXPECTED_CONSUMER_COMMIT = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
SOURCES = {
    "crates/sparkplug-cuda/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "crates/sparkplug-cuda/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "crates/sparkplug-cuda/kernels/k03_batch.cu": "2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1",
    "crates/sparkplug-cuda/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "crates/sparkplug-cuda/kernels/k03_linear.cuh": "b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef",
    "crates/sparkplug-cuda/prototypes/hosttest/emu/k03_emu.cpp": "d3934533c6449638d53244f70e5b135eb9eefd0c5c2aa57782170a68dee9a9a8",
    "crates/sparkplug-cuda/prototypes/k03_small_m/k03_small_m.cu": "776e1d05903fcf2e498806c0dcca5461dde00323c28c5cd5392b48970d55633f",
    "crates/sparkplug-cuda/prototypes/k03_small_m/k03_small_m.h": "b877c604cc3bcdd0397159f9fcf942da79c8876584bdc833751ca7eacb109163",
    "crates/sparkplug-cuda/shim/rt_internal.h": "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
}

_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.tanhf.argtypes = [ctypes.c_float]
_LIBM.tanhf.restype = ctypes.c_float


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & MASK32))[0]


def f32_to_bf16(x: float) -> int:
    b = f32_to_bits(x)
    if (b & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((b >> 16) | 0x0040) & 0xFFFF
    lsb = (b >> 16) & 1
    return ((b + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_to_f32(b: int) -> float:
    return f32_from_bits((b & 0xFFFF) << 16)


def round_bf16(x: float) -> float:
    return bf16_to_f32(f32_to_bf16(x))


def f32_to_f16(x: float) -> int:
    u = f32_to_bits(x)
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFF_FFFF
    if a > 0x7F80_0000:
        return 0x7FFF
    if a >= 0x477F_F000:
        return sign | 0x7C00
    e = max(113, a >> 23)
    scaled = f32_from_bits(a) * f32_from_bits((264 - e) << 23)
    steps = int(round(scaled))
    return (sign | (((e - 113) << 10) + steps)) & 0xFFFF


def f16_to_f32(h: int) -> float:
    sign = (h & 0x8000) << 16
    e = (h >> 10) & 31
    m = h & 1023
    if e == 31:
        return f32_from_bits(0x7FFF_FFFF if m else (sign | 0x7F80_0000))
    if e == 0:
        return f32_from_bits(sign | f32_to_bits(f32(float(m) * (2.0**-24))))
    return f32_from_bits(sign | ((e + 112) << 23) | (m << 13))


def e4m3_to_f32(c: int) -> float:
    e = (c >> 3) & 15
    m = c & 7
    if e == 15 and m == 7:
        v = f32_from_bits(0x7FC0_0000)
    elif e == 0:
        v = f32(float(m) * 0.001953125)
    else:
        v = f32_from_bits(((e + 120) << 23) | (m << 20))
    return -v if (c & 0x80) else v


def e8m0_to_f32(e: int) -> float:
    if e == 255:
        return f32_from_bits(0x7FC0_0000)
    return f32_from_bits((e << 23) if e else 0x0040_0000)


def splitmix64_like(i: int) -> int:
    x = (i + 0x9E37_79B9_7F4A_7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def generate_mxfp8_fixture(n: int, k: int, max_rows: int, salt: int) -> tuple[bytes, bytes, bytes]:
    groups = k // 32
    stride = ((groups * 528 + 127) // 128) * 128
    codes = k * 16
    w = bytearray((n // 16) * stride)
    for i in range(len(w)):
        h = splitmix64_like(salt ^ 0x3F8 ^ i)
        if i % stride < codes:
            b = h & 0xFF
            w[i] = 0x3C if (b & 0x7F) == 0x7F else b
        else:
            w[i] = 118 + (h % 6)
    x = bytearray(max_rows * k * 2)
    for i in range(max_rows * k):
        h = splitmix64_like(salt ^ (i * 31 + 7))
        v = f32(f32(float(h % 20001) - 10000.0) / 10000.0)
        act = f32(f32(f32(v * v) * v) * (24.0 if ((h >> 40) & 63) == 0 else 3.0))
        struct.pack_into("<H", x, 2 * i, f32_to_bf16(act))
    add = bytearray(max_rows * n * 2)
    for i in range(max_rows * n):
        h = splitmix64_like(77 ^ (i * 31 + 7))
        v = f32(f32(float(h % 20001) - 10000.0) / 10000.0)
        act = f32(f32(f32(v * v) * v) * (24.0 if ((h >> 40) & 63) == 0 else 3.0))
        struct.pack_into("<H", add, 2 * i, f32_to_bf16(act))
    return bytes(w), bytes(x), bytes(add)


def generate_bf16_fixture(n: int, k: int, max_rows: int, salt: int) -> tuple[bytes, bytes]:
    w = bytearray(n * k * 2)
    for i in range(n * k):
        h = splitmix64_like(salt ^ 0xBF16 ^ i)
        wv = f32(f32(float(h % 4001) - 2000.0) / 16000.0)
        struct.pack_into("<H", w, 2 * i, f32_to_bf16(wv))
    x = bytearray(max_rows * k * 2)
    for i in range(max_rows * k):
        h = splitmix64_like(salt ^ (i * 31 + 7))
        v = f32(f32(float(h % 20001) - 10000.0) / 10000.0)
        act = f32(f32(f32(v * v) * v) * (24.0 if ((h >> 40) & 63) == 0 else 3.0))
        struct.pack_into("<H", x, 2 * i, f32_to_bf16(act))
    return bytes(w), bytes(x)


def decode_smem(fmt: str, ks: int, m: int, k: int) -> int:
    act = (m * k * 2 + 15) & ~15
    int4_extra = (k // 32) * 8 if fmt == "int4" else 0
    return 4 * (256 + 4 * ks * 128 + 512 + int4_extra) + act


def decode_ksplit(fmt: str, hint: int, n: int, k: int) -> int:
    tiles = n // 16
    groups = k // 32
    if hint in (2, 4, 8):
        ks = hint
    elif tiles >= 768:
        ks = 1
    elif tiles >= 384:
        ks = 2
    elif tiles >= 192:
        ks = 4
    else:
        ks = 8
    while ks > 1 and (ks > groups or decode_smem(fmt, ks, 1, k) > K_SMEM_LIMIT):
        ks //= 2
    return ks


def u4_smem(groups: int) -> int:
    return 4 * (groups * 70 + 24 * 80)


def u4_rows_smem(groups: int, rows: int, warps: int = 24) -> int:
    return 4 * (((rows + 1) // 2) * groups * 64 + rows * groups * 6 + warps * (64 + 16 * rows))


def u4_ksplit(tiles: int, groups: int) -> int:
    for c in (12, 8, 6, 4, 3, 2):
        if c * 4 <= groups and tiles * c <= 96 * 24:
            return c
    return 1


def independent_selector(fmt: str, n: int, k: int, rows: int, ksplit_hint: int, commit: bool, epilogue: str = "f32") -> bool:
    if commit or rows < 2 or rows > 32 or (n % 16) != 0 or (k % 32) != 0:
        return False
    if fmt not in ("mxfp8", "int4"):
        return False
    tiles = n // 16
    groups = k // 32
    u4 = fmt == "int4" and (groups % 16 == 0) and epilogue != "wht64" and u4_smem(groups) <= K_SMEM_LIMIT
    ks = u4_ksplit(tiles, groups) if u4 else decode_ksplit(fmt, ksplit_hint, n, k)
    if n * rows * ks * 4 > SPK_LINEAR_PARTS_BYTES:
        return False
    if rows <= 4:
        return u4 and u4_rows_smem(groups, rows, 24) > K_SMEM_LIMIT
    return u4 or rows > 8 or decode_smem(fmt, ks, rows, k) > K_SMEM_LIMIT


def independent_decode_launches_mxfp8(n: int, k: int, rows: int, ksplit_hint: int) -> list[dict]:
    tiles = n // 16
    ks = decode_ksplit("mxfp8", ksplit_hint, n, k)
    per = min(rows, 8)
    while per > 1 and decode_smem("mxfp8", ks, per, k) > K_SMEM_LIMIT:
        per -= 1
    launches = []
    for r in range(0, rows, per):
        m = min(per, rows - r)
        launches.append(
            {
                "block": [128 * ks, 1, 1],
                "grid": [(tiles + 3) // 4, 1, 1],
                "kernel": "k_linear_decode<W_MXFP8>",
                "shared_bytes": decode_smem("mxfp8", ks, m, k),
                "tag": "K03 linear_decode",
            }
        )
    return launches


def independent_k_linear_decode_mxfp8(
    w: bytes,
    x_bf16: bytes,
    add_bf16: bytes,
    n: int,
    k: int,
    rows: int,
    ksplit_hint: int,
    epilogue: str = "f32",
    clamp: float = 16.0,
) -> bytes:
    groups = k // 32
    stride = ((groups * 528 + 127) // 128) * 128
    tiles = n // 16
    ks = decode_ksplit("mxfp8", ksplit_hint, n, k)
    per = min(rows, 8)
    while per > 1 and decode_smem("mxfp8", ks, per, k) > K_SMEM_LIMIT:
        per -= 1

    xs_f64 = [float(f16_to_f32(f32_to_f16(bf16_to_f32(struct.unpack_from("<H", x_bf16, 2 * i)[0])))) for i in range(rows * k)]
    lut_f64 = [float(f16_to_f32(f32_to_f16(e4m3_to_f32(c)))) for c in range(256)]

    decoded_tiles = []
    for tl in range(tiles):
        tbase = tl * stride
        tile_groups = []
        for g in range(groups):
            a_mat = [[0.0] * 32 for _ in range(16)]
            for sub in range(2):
                sub_off = tbase + (2 * g + sub) * 256
                for lane in range(32):
                    q = struct.unpack_from("<Q", w, sub_off + 8 * lane)[0]
                    tq = lane & 3
                    r_lo = lane >> 2
                    for e_idx in range(8):
                        b = (q >> (8 * e_idx)) & 0xFF
                        row_a = r_lo + 8 * ((e_idx // 2) % 2)
                        col_a = sub * 16 + 2 * tq + (e_idx % 2) + 8 * (e_idx // 4)
                        a_mat[row_a][col_a] = lut_f64[b]
            sc_off = tbase + groups * 512 + g * 16
            scales = [e8m0_to_f32(w[sc_off + r]) for r in range(16)]
            tile_groups.append((a_mat, scales))
        decoded_tiles.append(tile_groups)

    f32_vals = [[0.0] * n for _ in range(rows)]
    for r0 in range(0, rows, per):
        m_chunk = min(per, rows - r0)
        for tl in range(tiles):
            tile_groups = decoded_tiles[tl]
            part = [[[0.0] * ks for _ in range(m_chunk)] for _ in range(16)]
            for kp in range(ks):
                g0 = (kp * groups) // ks
                g1 = ((kp + 1) * groups) // ks
                for g in range(g0, g1):
                    a_mat, scales = tile_groups[g]
                    for mr in range(m_chunk):
                        x_row = xs_f64[(r0 + mr) * k + g * 32 : (r0 + mr) * k + (g + 1) * 32]
                        for row_a in range(16):
                            s0 = 0.0
                            for kk in range(16):
                                s0 += a_mat[row_a][kk] * x_row[kk]
                            c1 = f32(s0)
                            s1 = float(c1)
                            for kk in range(16, 32):
                                s1 += a_mat[row_a][kk] * x_row[kk]
                            c2 = f32(s1)
                            part[row_a][mr][kp] = f32(part[row_a][mr][kp] + f32(scales[row_a] * c2))
            for mr in range(m_chunk):
                for row_a in range(16):
                    acc = 0.0
                    for kp in range(ks):
                        acc = f32(acc + part[row_a][mr][kp])
                    f32_vals[r0 + mr][tl * 16 + row_a] = acc

    if epilogue == "f32":
        out = bytearray(rows * n * 4)
        for r in range(rows):
            for col in range(n):
                struct.pack_into("<f", out, 4 * (r * n + col), f32_vals[r][col])
        return bytes(out)

    out = bytearray(rows * n * 2)
    for r in range(rows):
        if epilogue == "wht64":
            for b0 in range(0, n, 64):
                blk = f32_vals[r][b0 : b0 + 64]
                for nl in range(64):
                    acc = 0.0
                    for i in range(64):
                        neg = ((WHT_SIGN_MASK >> i) & 1) ^ ((i & nl).bit_count() & 1)
                        acc = f32(acc + (-blk[i] if neg else blk[i]))
                    struct.pack_into("<H", out, 2 * (r * n + b0 + nl), f32_to_f16(f32(acc * 0.125)))
        else:
            for col in range(n):
                v = f32_vals[r][col]
                idx = r * n + col
                if epilogue == "bf16":
                    code = f32_to_bf16(v)
                elif epilogue == "half":
                    code = f32_to_f16(v)
                elif epilogue == "add":
                    add_bf = struct.unpack_from("<H", add_bf16, 2 * idx)[0]
                    code = f32_to_bf16(f32(v + bf16_to_f32(add_bf)))
                elif epilogue == "relu2":
                    rx = round_bf16(v)
                    th = float(_LIBM.tanhf(ctypes.c_float(f32(rx / clamp))))
                    c = round_bf16(f32(clamp * th))
                    pos = c if c > 0.0 else 0.0
                    code = f32_to_bf16(round_bf16(f32(pos * pos)))
                else:
                    raise ValueError(f"unknown epilogue {epilogue}")
                struct.pack_into("<H", out, 2 * idx, code)
    return bytes(out)


def independent_k_linear_decode_bf16_f32(w_bf16: bytes, x_bf16: bytes, n: int, k: int, rows: int) -> bytes:
    """Independent scalar model of k_linear_decode_bf16 (32-lane stride accumulation + xor butterfly reduction)."""
    wv = [bf16_to_f32(struct.unpack_from("<H", w_bf16, 2 * i)[0]) for i in range(n * k)]
    xv = [bf16_to_f32(struct.unpack_from("<H", x_bf16, 2 * i)[0]) for i in range(rows * k)]
    out = bytearray(rows * n * 4)
    for r in range(rows):
        xr = xv[r * k : (r + 1) * k]
        for col in range(n):
            wc = wv[col * k : (col + 1) * k]
            lanes = [0.0] * 32
            for lane in range(32):
                acc = 0.0
                for kk in range(lane, k, 32):
                    acc = f32(acc + f32(wc[kk] * xr[kk]))
                lanes[lane] = acc
            for o in (16, 8, 4, 2, 1):
                lanes = [f32(lanes[l] + lanes[l ^ o]) for l in range(32)]
            struct.pack_into("<f", out, 4 * (r * n + col), lanes[0])
    return bytes(out)


def diff_bytes_and_words(expected: bytes, got: bytes) -> dict:
    assert len(expected) == len(got)
    diff_bytes = 0
    first_byte = None
    for i, (eb, gb) in enumerate(zip(expected, got)):
        if eb != gb:
            diff_bytes += 1
            if first_byte is None:
                first_byte = {"byte_index": i, "expected_u8": eb, "got_u8": gb}
    diff_words = 0
    first_word = None
    for wi in range(0, len(expected), 4):
        ew = struct.unpack_from("<I", expected, wi)[0]
        gw = struct.unpack_from("<I", got, wi)[0]
        if ew != gw:
            diff_words += 1
            if first_word is None:
                first_word = {
                    "word_index": wi // 4,
                    "row": (wi // 4) // 64,
                    "col": (wi // 4) % 64,
                    "expected_u32_hex": f"{ew:08x}",
                    "got_u32_hex": f"{gw:08x}",
                }
    return {
        "total_bytes": len(expected),
        "differing_bytes": diff_bytes,
        "first_differing_byte": first_byte,
        "total_u32_words": len(expected) // 4,
        "differing_u32_words": diff_words,
        "first_differing_u32_word": first_word,
    }


def read_git_provenance(repo: Path) -> dict | None:
    if not (repo / ".git").exists():
        return None
    branch = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    tree = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD^{tree}"], text=True).strip()
    commit_iso = subprocess.check_output(["git", "-C", str(repo), "log", "-1", "--format=%cI"], text=True).strip()
    porcelain = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain=v1", "--untracked-files=all"], text=True
    ).strip()
    return {
        "branch": branch,
        "head": head,
        "tree": tree,
        "commit_iso": commit_iso,
        "worktree_clean": porcelain == "",
    }


def chmod_tree_readable(root: Path) -> None:
    os.chmod(root, 0o755)
    for p in root.rglob("*"):
        if p.is_dir():
            os.chmod(p, 0o755)
        elif p.is_file():
            os.chmod(p, 0o644)


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: k03_batch_selector.py <sparkplug_root> <artifact_out_dir>\n")
        return 2

    standalone_root = Path(__file__).resolve().parents[1]
    consumer_root = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        log_lines.append(msg)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log(f"started_utc={started_utc}")

    cxx = os.environ.get("CXX", "g++")
    gxx_ver = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]
    arch = platform.machine()
    standalone_prov = read_git_provenance(standalone_root)
    consumer_prov = read_git_provenance(consumer_root)
    standalone_digests = {rel: sha256_file(standalone_root / rel) for rel in STANDALONE_FILES}

    log(f"toolchain={gxx_ver} arch={arch}")
    if standalone_prov is not None:
        log(
            f"standalone_git: branch={standalone_prov['branch']} head={standalone_prov['head']} "
            f"tree={standalone_prov['tree']} commit_iso={standalone_prov['commit_iso']} "
            f"clean={standalone_prov['worktree_clean']}"
        )
    log(f"standalone_file_sha256={json.dumps(standalone_digests, sort_keys=True)}")

    # Verify consumer source pins + shared adapter source.sha256 list
    for rel, want_sha in sorted(SOURCES.items()):
        got_sha = sha256_file(consumer_root / rel)
        if got_sha != want_sha:
            sys.exit(f"INVALID_CONSUMER_PIN: {rel} got {got_sha} want {want_sha}")
    subprocess.run(
        ["sha256sum", "--strict", "--quiet", "-c", str(standalone_root / "adapters/sparkplug/source.sha256")],
        cwd=str(consumer_root),
        check=True,
    )
    if consumer_prov is not None:
        assert consumer_prov["head"] == EXPECTED_CONSUMER_COMMIT, f"unexpected consumer HEAD {consumer_prov['head']}"
        assert consumer_prov["worktree_clean"] is True, "consumer checkout must be clean"
        log(f"consumer_git: head={consumer_prov['head']} tree={consumer_prov['tree']} clean=true")
    log(f"consumer_source_pins={len(SOURCES)}/{len(SOURCES)}_OK adapter_source_sha256=16/16_OK")

    # Pre-freeze independent Python scalar predictions BEFORE C++ compilation/execution
    wA, xA33, addA33 = generate_mxfp8_fixture(64, 512, 33, 579)
    pred_suiteA_decode_f32_33 = independent_k_linear_decode_mxfp8(wA, xA33, addA33, 64, 512, 33, 8, "f32")
    pred_suiteA_epis_r8 = {
        epi: independent_k_linear_decode_mxfp8(wA, xA33[: 8 * 512 * 2], addA33[: 8 * 64 * 2], 64, 512, 8, 8, epi)
        for epi in ("f32", "bf16", "relu2", "add", "half", "wht64")
    }

    wB, xB6, addB6 = generate_mxfp8_fixture(64, 8192, 6, 913)
    pred_suiteB_decode_f32_6 = independent_k_linear_decode_mxfp8(wB, xB6, addB6, 64, 8192, 6, 2, "f32")

    wC, xC25, addC25 = generate_mxfp8_fixture(49152, 32, 25, 1234)
    strideC = ((1 * 528 + 127) // 128) * 128
    pred_suiteC_first64_25 = independent_k_linear_decode_mxfp8(
        wC[: 4 * strideC], xC25, addC25[: 25 * 64 * 2], 64, 32, 25, 1, "f32"
    )

    wF_bf16, xF_bf16 = generate_bf16_fixture(64, 256, 33, 3001)
    pred_suiteF_bf16_33 = independent_k_linear_decode_bf16_f32(wF_bf16, xF_bf16, 64, 256, 33)

    pred_b1_diffs = {
        str(r): diff_bytes_and_words(bytes([0x11]) * (r * 256), pred_suiteA_decode_f32_33[: r * 256])
        for r in (9, 16, 24, 32)
    }
    pred_b2_suiteB_r6_diff = diff_bytes_and_words(bytes([0x11]) * (6 * 256), pred_suiteB_decode_f32_6)
    pred_b3_r32_diff = pred_b1_diffs["32"]

    # Level-A comparator self-tests
    la_refusal = bytearray([0x11] * 2304)
    la_refusal[0] = 0x12
    la_refusal_diff = diff_bytes_and_words(bytes([0x11] * 2304), bytes(la_refusal))
    assert la_refusal_diff["differing_bytes"] == 1
    la_scalar = bytearray(pred_suiteA_epis_r8["f32"])
    w0 = struct.unpack_from("<I", la_scalar, 0)[0]
    struct.pack_into("<I", la_scalar, 0, (w0 + 1) & MASK32)
    la_scalar_diff = diff_bytes_and_words(pred_suiteA_epis_r8["f32"], bytes(la_scalar))
    assert la_scalar_diff["differing_u32_words"] == 1
    log("level_a_comparator_selftests=2/2_PASS")

    base_flags = [
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-strict-aliasing",
        "-U_FORTIFY_SOURCE",
        "-fno-extern-tls-init",
        "-ffp-contract=off",
        "-Wno-unknown-pragmas",
        "-Wno-attributes",
    ]
    inc_flags = [
        f"-I{standalone_root / 'tests'}",
        f"-I{standalone_root / 'adapters/sparkplug'}",
        f"-I{standalone_root / 'emu'}",
        f"-I{standalone_root / 'emu/include'}",
        "-isystem",
        str(consumer_root / "crates/sparkplug-cuda/kernels"),
        "-isystem",
        str(consumer_root / "crates/sparkplug-cuda/prototypes/k03_small_m"),
        "-isystem",
        str(consumer_root / "crates/sparkplug-cuda/shim"),
        "-isystem",
        str(consumer_root / "crates/sparkplug-cuda/include"),
    ]
    env_clean = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C"}

    compiler_log_records: list[dict] = []

    def run_cxx(step_name: str, args: list[str]) -> None:
        proc = subprocess.run([cxx, *args], env=env_clean, capture_output=True, text=True)
        stderr_text = proc.stderr
        stdout_text = proc.stdout
        warn_lines = [ln for ln in stderr_text.splitlines() if "warning:" in ln]
        rec = {
            "step": step_name,
            "rc": proc.returncode,
            "stdout_bytes": len(stdout_text.encode("utf-8")),
            "stderr_bytes": len(stderr_text.encode("utf-8")),
            "warning_lines": len(warn_lines),
        }
        compiler_log_records.append(rec)
        log(
            f"cxx[{step_name}]: rc={proc.returncode} stdout_bytes={rec['stdout_bytes']} "
            f"stderr_bytes={rec['stderr_bytes']} warnings={rec['warning_lines']}"
        )
        if proc.returncode != 0:
            sys.stderr.write(f"compile step {step_name} failed:\n{stdout_text}\n{stderr_text}\n")
            raise subprocess.CalledProcessError(proc.returncode, [cxx, *args])

    batch_cu_text = (consumer_root / "crates/sparkplug-cuda/kernels/k03_batch.cu").read_text()
    assert batch_cu_text.count("a->rows > kBatchRows") == 1
    assert batch_cu_text.count("w.format != SPK_FMT_INT4G32_T16 && w.format != SPK_FMT_MXFP8_T16") == 1

    bin_shas: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="k03-batch-selector-build-") as tmp:
        tdir = Path(tmp)

        # Verify -Werror actively rejects a deliberate warning in scratch before building test binaries
        werr_probe = tdir / "werror_probe.cpp"
        werr_probe.write_text("int main(int unused_argc, char**) { return 0; }\n")
        probe_res = subprocess.run(
            [cxx, *base_flags, "-c", str(werr_probe), "-o", str(tdir / "werror_probe.o")],
            env=env_clean,
            capture_output=True,
            text=True,
        )
        assert probe_res.returncode != 0 and "-Werror=unused-parameter" in probe_res.stderr
        log("werror_active_probe=PASS (-Werror=unused-parameter enforced)")

        # Compile shared core, runtime, and multi-format harness objects once
        obj_api = tdir / "api.o"
        obj_core = tdir / "cuda_emu.o"
        obj_rt = tdir / "runtime.o"
        obj_main = tdir / "k03_batch_selector_main.o"

        run_cxx("api.o", [*base_flags, f"-I{standalone_root / 'emu'}", f"-I{standalone_root / 'emu/include'}", "-c", str(standalone_root / "emu/api.cpp"), "-o", str(obj_api)])
        run_cxx("cuda_emu.o", [*base_flags, f"-I{standalone_root / 'emu'}", f"-I{standalone_root / 'emu/include'}", "-c", str(standalone_root / "emu/cuda_emu.cpp"), "-o", str(obj_core)])
        run_cxx("runtime.o", [*base_flags, *inc_flags, "-c", str(standalone_root / "adapters/sparkplug/runtime.cpp"), "-o", str(obj_rt)])
        run_cxx("k03_batch_selector_main.o", [*base_flags, *inc_flags, "-c", str(standalone_root / "tests/k03_batch_selector.cpp"), "-o", str(obj_main)])

        # 1. Fixed multi-TU build: separate selector TU (`#include "k03_batch_selector.h"`) + main harness TU
        sel_fixed_src = tdir / "sel_fixed.cpp"
        sel_fixed_src.write_text(
            '#include "k03_batch_selector.h"\n'
            "void k03_selector_unit_require_build() { emu::require_build(); }\n"
        )
        obj_sel_fixed = tdir / "sel_fixed.o"
        bin_fixed = tdir / "k03_batch_selector_fixed"
        run_cxx("sel_fixed.o", [*base_flags, *inc_flags, "-c", str(sel_fixed_src), "-o", str(obj_sel_fixed)])
        run_cxx("link_fixed", [str(obj_api), str(obj_core), str(obj_rt), str(obj_sel_fixed), str(obj_main), "-o", str(bin_fixed)])
        bin_shas["fixed"] = sha256_file(bin_fixed)
        subprocess.run([str(bin_fixed), "fixed", str(out_dir)], env=env_clean, check=True)

        # 2. Paired strong-stub ODR check: link `sel_fixed.o` WITH a companion TU defining strong `spk_linear_batch`
        # (matching `hosttest/emu/k03_emu.cpp:17` after removing only `k03_emu.cpp:16`'s false predicate).
        strong_stub_src = tdir / "paired_strong_stub.cpp"
        strong_stub_src.write_text(
            "#include <cuda_emu.h>\n"
            "SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs*, bool) {\n"
            '  return spk_fail(rt, SPK_E_UNSUPPORTED, "the batch kernels are not here");\n'
            "}\n"
        )
        obj_strong_stub = tdir / "paired_strong_stub.o"
        bin_paired = tdir / "k03_batch_selector_paired_strong_stub"
        run_cxx("paired_strong_stub.o", [*base_flags, *inc_flags, "-c", str(strong_stub_src), "-o", str(obj_strong_stub)])
        run_cxx(
            "link_paired_strong_stub",
            [str(obj_api), str(obj_core), str(obj_rt), str(obj_sel_fixed), str(obj_strong_stub), str(obj_main), "-o", str(bin_paired)],
        )
        bin_shas["paired_strong_stub"] = sha256_file(bin_paired)
        subprocess.run([str(bin_paired), "paired_strong_stub", str(out_dir)], env=env_clean, check=True)

        # 3. Four Level-B fault binaries built in scratch only
        cap31_cu = tdir / "k03_batch_cap31.cu"
        cap31_cu.write_text(batch_cu_text.replace("a->rows > kBatchRows", "a->rows > 31u"))

        bf16_acc_cu = tdir / "k03_batch_bf16_accepted.cu"
        bf16_acc_cu.write_text(
            batch_cu_text.replace(
                "w.format != SPK_FMT_INT4G32_T16 && w.format != SPK_FMT_MXFP8_T16",
                "w.format != SPK_FMT_INT4G32_T16 && w.format != SPK_FMT_MXFP8_T16 && w.format != SPK_FMT_RAW_BF16",
            )
        )

        fault_sources = {
            "fault_false_stub": (
                "#include <cuda_emu.h>\n#include \"api.h\"\n"
                "void k03_selector_unit_require_build() { emu::require_build(); }\n"
                "bool spk_linear_batch_takes(const SpkLinearArgs*) { return false; }\n"
                "SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs*, bool) {\n"
                '  return spk_fail(rt, SPK_E_UNSUPPORTED, "the batch kernels are not here");\n}\n'
            ),
            "fault_naive_9to32": (
                "#include <cuda_emu.h>\n#include \"api.h\"\n"
                "void k03_selector_unit_require_build() { emu::require_build(); }\n"
                "bool spk_linear_batch_takes(const SpkLinearArgs* a) {\n"
                "  return a->row_sel != SPK_ROWS_COMMIT && a->rows >= 9u && a->rows <= 32u;\n}\n"
                "SpkStatus spk_linear_batch(SpkRt* rt, const SpkLinearArgs*, bool) {\n"
                '  return spk_fail(rt, SPK_E_UNSUPPORTED, "the batch kernels are not here");\n}\n'
            ),
            "fault_cap31": (
                '#define K03_BATCH_CU_SOURCE <k03_batch_cap31.cu>\n'
                '#include "k03_batch_selector.h"\n'
                "void k03_selector_unit_require_build() { emu::require_build(); }\n"
            ),
            "fault_bf16_accepted": (
                '#define K03_BATCH_CU_SOURCE <k03_batch_bf16_accepted.cu>\n'
                '#include "k03_batch_selector.h"\n'
                "void k03_selector_unit_require_build() { emu::require_build(); }\n"
            ),
        }

        for mode_name, src_code in fault_sources.items():
            fsrc = tdir / f"{mode_name}.cpp"
            fsrc.write_text(src_code)
            fobj = tdir / f"{mode_name}.o"
            fbin = tdir / f"bin_{mode_name}"
            run_cxx(f"{mode_name}.o", [*base_flags, *inc_flags, "-isystem", str(tdir), "-c", str(fsrc), "-o", str(fobj)])
            run_cxx(f"link_{mode_name}", [str(obj_api), str(obj_core), str(obj_rt), str(fobj), str(obj_main), "-o", str(fbin)])
            bin_shas[mode_name] = sha256_file(fbin)
            subprocess.run([str(fbin), mode_name, str(out_dir)], env=env_clean, check=True)

    total_stderr_bytes = sum(r["stderr_bytes"] for r in compiler_log_records)
    total_warning_lines = sum(r["warning_lines"] for r in compiler_log_records)
    assert total_stderr_bytes == 0 and total_warning_lines == 0

    if consumer_prov is not None:
        assert read_git_provenance(consumer_root)["worktree_clean"] is True

    obs_fixed = json.loads((out_dir / "obs_fixed.json").read_text())
    obs_paired = json.loads((out_dir / "obs_paired_strong_stub.json").read_text())
    obs_b1 = json.loads((out_dir / "obs_fault_false_stub.json").read_text())
    obs_b2 = json.loads((out_dir / "obs_fault_naive_9to32.json").read_text())
    obs_b3 = json.loads((out_dir / "obs_fault_cap31.json").read_text())
    obs_b4 = json.loads((out_dir / "obs_fault_bf16_accepted.json").read_text())

    # Verify paired strong-stub ODR run agrees identically across Suites A, B, C, E, F
    for key in ("suite_a_mxfp8_rows_1_to_33", "suite_b_mxfp8_smem_boundary", "suite_c_parts_limit", "suite_e_int4_branches", "suite_f_raw_bf16"):
        assert obs_paired[key] == obs_fixed[key], f"ODR paired strong stub differed on {key}"
    log("paired_strong_stub_odr_check=PASS (multi-TU weak+strong spk_linear_batch linked cleanly and matched fixed)")

    # Verify Suite A (MXFP8 rows 1..33)
    for r in range(1, 34):
        rec = obs_fixed["suite_a_mxfp8_rows_1_to_33"][str(r)]
        want_takes = independent_selector("mxfp8", 64, 512, r, 8, False)
        assert rec["batch_takes"] == want_takes
        assert rec["front_guard"] is True and rec["back_guard"] is True
        if want_takes:
            assert rec["status"] == 2 and rec["launches"] == [] and rec["first_byte"] == 17 and rec["all_17"] is True
        else:
            assert rec["status"] == 0 and rec["launches"] == independent_decode_launches_mxfp8(64, 512, r, 8)
    for r in (1, 8, 33):
        assert (out_dir / f"suiteA_out_r{r}_fixed.bin").read_bytes() == pred_suiteA_decode_f32_33[: r * 256]
    for r in (9, 16, 24, 32):
        assert (out_dir / f"suiteA_out_r{r}_fixed.bin").read_bytes() == bytes([0x11]) * (r * 256)
    log("suite_a_mxfp8_rows_1_to_33=33/33_PASS")

    # Verify Suite B (MXFP8 sub-9-row smem overflow)
    for r in (4, 5):
        assert (out_dir / f"suiteB_out_r{r}_fixed.bin").read_bytes() == pred_suiteB_decode_f32_6[: r * 256]
    assert (out_dir / "suiteB_out_r6_fixed.bin").read_bytes() == bytes([0x11]) * (6 * 256)
    assert obs_fixed["suite_b_mxfp8_smem_boundary"]["6"]["status"] == 2
    log("suite_b_mxfp8_smem_boundary=3/3_PASS")

    # Verify Suite C (SPK_LINEAR_PARTS_BYTES 4,718,592B capacity cap)
    assert obs_fixed["suite_c_parts_limit"]["24"]["status"] == 2
    assert obs_fixed["suite_c_parts_limit"]["25"]["status"] == 0 and len(obs_fixed["suite_c_parts_limit"]["25"]["launches"]) == 4
    assert (out_dir / "suiteC_out_r25_row0_fixed.bin").read_bytes() == pred_suiteC_first64_25[:256]
    assert (out_dir / "suiteC_out_r25_row24_fixed.bin").read_bytes() == pred_suiteC_first64_25[24 * 256 : 25 * 256]
    log("suite_c_parts_capacity_boundary=2/2_PASS")

    # Verify Suite D (6 epilogues + commit_row + invalid guards)
    for epi, want_bytes in pred_suiteA_epis_r8.items():
        assert (out_dir / f"suiteD_epi_{epi}_r8.bin").read_bytes() == want_bytes
    log("suite_d_epilogues_commit_invalid=PASS")

    # Verify Suite E (INT4G32_T16 branches against independent Python selector)
    se = obs_fixed["suite_e_int4_branches"]
    assert se["u4_r1_to_4_all_false"] is all(not independent_selector("int4", 64, 1536, r, 0, False) for r in range(1, 5))
    assert se["u4_r5_takes"] is independent_selector("int4", 64, 1536, 5, 0, False) is True
    assert se["u4_r33_takes"] is independent_selector("int4", 64, 1536, 33, 0, False) is False
    assert se["wide_k8704_r2_takes"] is independent_selector("int4", 64, 8704, 2, 0, False) is False
    assert se["wide_k8704_r3_takes"] is independent_selector("int4", 64, 8704, 3, 0, False) is True
    assert se["non_u4_r8"]["status"] == 0 and len(se["non_u4_r8"]["launches"]) == 1
    assert se["non_u4_r9"]["status"] == 2 and se["non_u4_r9"]["launches"] == [] and se["non_u4_r9"]["all_17"] is True
    assert se["non_u4_r32"]["status"] == 2 and se["non_u4_r32"]["launches"] == []
    assert se["non_u4_r33"]["status"] == 0 and len(se["non_u4_r33"]["launches"]) == 5
    log("suite_e_int4_branches=PASS (u4 normal r1..4/r5..32/r33/commit/WHT64, wide-K u4_rows_smem r2 vs r3..4, non-u4 live decode & refusal)")

    # Verify Suite F (RAW_BF16 live decode against independent Python BF16 scalar oracle)
    for r in (1, 8, 9, 32, 33):
        got_bf = (out_dir / f"suiteF_bf16_out_r{r}_fixed.bin").read_bytes()
        assert got_bf == pred_suiteF_bf16_33[: r * 256], f"Suite F RAW_BF16 r={r} scalar mismatch"
    log("suite_f_raw_bf16=PASS (rows 1,4,8,9,16,24,32,33 never select batch; outputs match independent BF16 scalar oracle)")

    # Verify Fault Controls B1..B4
    b1_actual_diffs = {}
    for r, want_launches in ((9, 2), (16, 2), (24, 3), (32, 4)):
        rec = obs_b1["suite_a_mxfp8_rows_1_to_33"][str(r)]
        assert rec["status"] == 0 and len(rec["launches"]) == want_launches
        got_stub = (out_dir / f"suiteA_out_r{r}_fault_false_stub.bin").read_bytes()
        d = diff_bytes_and_words(bytes([0x11]) * (r * 256), got_stub)
        assert d == pred_b1_diffs[str(r)]
        b1_actual_diffs[str(r)] = d
    assert obs_b1["suite_e_int4_branches"]["u4_r5_takes"] is False and obs_b1["suite_e_int4_branches"]["wide_k8704_r3_takes"] is False
    log("fault_control_b1_false_stub=CAUGHT")

    b2_r6_bytes = (out_dir / "suiteB_out_r6_fault_naive_9to32.bin").read_bytes()
    b2_r6_actual_diff = diff_bytes_and_words(bytes([0x11]) * (6 * 256), b2_r6_bytes)
    assert b2_r6_actual_diff == pred_b2_suiteB_r6_diff
    assert obs_b2["suite_c_parts_limit"]["25"]["status"] == 2
    assert obs_b2["suite_e_int4_branches"]["u4_r5_takes"] is False and obs_b2["suite_e_int4_branches"]["wide_k8704_r3_takes"] is False
    assert obs_b2["suite_f_raw_bf16"]["9"]["batch_takes"] is True and obs_fixed["suite_f_raw_bf16"]["9"]["batch_takes"] is False
    assert obs_b2["suite_f_raw_bf16"]["32"]["batch_takes"] is True and obs_fixed["suite_f_raw_bf16"]["32"]["batch_takes"] is False
    log("fault_control_b2_naive_9to32=CAUGHT (missed MXFP8 r=6, INT4 u4 r=5, wide-K r=3; falsely refused MXFP8 C r=25 & falsely selected BF16 r=9,32)")

    b3_r32_bytes = (out_dir / "suiteA_out_r32_fault_cap31.bin").read_bytes()
    b3_r32_actual_diff = diff_bytes_and_words(bytes([0x11]) * (32 * 256), b3_r32_bytes)
    assert b3_r32_actual_diff == pred_b3_r32_diff
    log("fault_control_b3_cap31=CAUGHT")

    for r_bf in ("9", "16", "24", "32"):
        assert obs_b4["suite_f_raw_bf16"][r_bf]["batch_takes"] is True
        assert obs_fixed["suite_f_raw_bf16"][r_bf]["batch_takes"] is False
    for r_bf in ("1", "4", "8", "33"):
        assert obs_b4["suite_f_raw_bf16"][r_bf]["batch_takes"] is False
    log("fault_control_b4_bf16_accepted=CAUGHT (spk_linear_batch_takes falsely returned true on RAW_BF16 rows 9,16,24,32)")

    ended_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log(f"ended_utc={ended_utc}")
    log("ALL_K03_BATCH_SELECTOR_GATES_PASS")

    log_path = out_dir / "run.log"
    log_path.write_text("\n".join(log_lines) + "\n")

    summary = {
        "schema": "sparkplug.k03-batch-selector-verification.v2",
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "toolchain": gxx_ver,
        "arch": arch,
        "standalone_git": standalone_prov,
        "standalone_files_sha256": standalone_digests,
        "consumer_git": consumer_prov,
        "consumer_sources_sha256": SOURCES,
        "compiler_invocations": compiler_log_records,
        "captured_compiler_stderr_bytes": total_stderr_bytes,
        "captured_compiler_warnings": total_warning_lines,
        "werror_probe_verified": True,
        "paired_strong_stub_odr_verified": True,
        "binaries_sha256": bin_shas,
        "suites": {
            "suite_a_mxfp8_rows_1_to_33": {"green_1_to_8": 8, "refused_9_to_32": 24, "fallback_green_33_launches": 5},
            "suite_b_mxfp8_smem_boundary": {"rows_4_5_green": True, "row_6_refused_status_2": True},
            "suite_c_parts_capacity_boundary": {"row_24_refused_status_2": True, "row_25_green_launches": 4},
            "suite_d_epilogues_commit_invalid": {
                "epilogues_r8_sha256": {k: sha256_bytes(v) for k, v in pred_suiteA_epis_r8.items()},
                "commit_rows_verified": ["rows=9,commit_row=2", "rows=32,commit_row=31"],
                "invalid_guards_passed": 3,
            },
            "suite_e_int4_branches": obs_fixed["suite_e_int4_branches"],
            "suite_f_raw_bf16": {
                f"r{r}_sha256": sha256_file(out_dir / f"suiteF_bf16_out_r{r}_fixed.bin")
                for r in (1, 8, 9, 32, 33)
            },
        },
        "fault_controls": {
            "level_b1_false_stub": {"outcome": "CAUGHT", "output_diffs": b1_actual_diffs, "predicted_equals_actual": True},
            "level_b2_naive_9to32": {"outcome": "CAUGHT", "suite_b_r6_diff": b2_r6_actual_diff, "predicted_equals_actual": True},
            "level_b3_cap31": {"outcome": "CAUGHT", "row32_diff": b3_r32_actual_diff, "predicted_equals_actual": True},
            "level_b4_bf16_accepted": {
                "outcome": "CAUGHT",
                "bf16_batch_takes_9_16_24_32": [obs_b4["suite_f_raw_bf16"][r_bf]["batch_takes"] for r_bf in ("9", "16", "24", "32")],
                "expected_batch_takes": [False, False, False, False],
                "predicted_equals_actual": True,
            },
            "level_a_selftests": {"refusal_byte_flip": la_refusal_diff, "scalar_1ulp_flip": la_scalar_diff},
        },
        "log_sha256": sha256_file(log_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    chmod_tree_readable(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
