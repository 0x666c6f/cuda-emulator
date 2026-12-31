#!/usr/bin/env python3
"""Run the standalone 256-entry page-table unmapped-hole C++ fixture on the CPU emulator.

  paged_hole.py [--falsify]

Builds tests/paged_hole/paged_hole.cpp against emu/api.cpp and emu/cuda_emu.cpp alone in a
temporary directory. Runs twice with
distinct scratch/output fills (0xEE, 0x11) and distinct warp-scheduler seeds, compares all four
cases with independently derived expected bytes pinned by literal SHA-256 digests via
tests/frozen_byte_compare.py, and with --falsify verifies that 11 remap/clobber/suppression
faults fail at their exact predicted byte offsets.
"""
import hashlib
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))

from frozen_byte_compare import MATCH, MISMATCH, compare  # noqa: E402

PAGE_TOKENS = 256
LAYERS = 2
LOGICAL_PAGES = 6
CAP_TOKENS = LOGICAL_PAGES * PAGE_TOKENS  # 1536
SPARE_PAGES = 3
PHYS_PAGES = LOGICAL_PAGES + SPARE_PAGES  # 9
PREFILL_N = 1024
HOLE_PAGE = 1  # [256, 512)
TOPK = 32
TOTAL_ROWS = 1044

GUARD = 512
GUARD_BYTE = 0xA5
STALE_BYTE = 0x5A
RUNS = ((0xEE, "0x9E3779B97F4A7C15"), (0x11, "0xD1B54A32D192ED03"))

MASK64 = 0xFFFFFFFFFFFFFFFF
MASK32 = 0xFFFFFFFF

_F32_P = struct.Struct("<f").pack
_F32_U = struct.Struct("<f").unpack
_U32_P = struct.Struct("<I").pack
_U32_U = struct.Struct("<I").unpack

CASES = (
    ("inorder_hole", 115200),
    ("shuffled_spare_guards", 107328),
    ("boundary_crossing", 66592),
    ("table_256_high_entry", 33312),
)

FROZEN = {
    "inputs": "4f625ce7666f108e8d1cf46c292c88f9c754e382551512bf3c5d8b00e8370a98",
    "inorder_hole": "a1d65ed392a8d6b2462e889d12a63b2ab430ac2adae95fa46eed109fee8612b1",
    "shuffled_spare_guards": "02b976579da833b78b0a7d68eb3e3331e4aa089a5259b6ea58a8c262ca1f513e",
    "boundary_crossing": "c2fc67f2d9f91270b325db20389964008f7987dfbcee1d7d9ecf0ab8060869da",
    "table_256_high_entry": "9b09a76653f4619d21d7da912abca3362927115503db54b2297128cfd2d36ac1",
}

FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fno-strict-aliasing",
    "-U_FORTIFY_SOURCE",
    "-fno-extern-tls-init",
    "-ffp-contract=off",
]

# Each fault: (old_line, new_line, [predicted_first_wrong_byte_per_case]).
FAULTS = {
    "remap 0xFFFFFFFF hole to physical page 0": (
        "  const uint32_t entry = page_table[page_idx];",
        "  const uint32_t entry = page_table[page_idx] == kPageUnmapped ? 0u : page_table[page_idx];",
        [162, 160, 17152, 33166],
    ),
    "mask page entry to low bits dropping 0xFFFFFFFF": (
        "  return ((uint64_t)entry << kPageShift) | (pos & (kPageTokens - 1u));",
        "  return ((uint64_t)(entry & 3u) << kPageShift) | (pos & (kPageTokens - 1u));",
        [2, 0, 32, 33166],
    ),
    "stale physical page read and written on unmapped hole": (
        "  if (!page_table) return pos;",
        "  if (!page_table || (pos >> kPageShift) == kHolePage) return pos;",
        [98466, 8192, 25344, 33166],
    ),
    "unmapped append clobbers 0xA5 spare pool page at record 5": (
        "  uint64_t dst_page = rec_at >> kPageShift;",
        "  uint64_t dst_page = (pos < cap_tokens && (rec_at >> kPageShift) == kPageUnmapped) ? (phys_pages - 1u) : (rec_at >> kPageShift);",
        [41120, 16544, 33536, 8576],
    ),
    "past-capacity append clobbers 0xA5 spare pool page at record 0": (
        "                              : ((uint64_t)kPageUnmapped << kPageShift);",
        "                              : (((uint64_t)(phys_pages - 1u) << kPageShift) | (pos & (kPageTokens - 1u)));",
        [40960, 16384, None, None],
    ),
    "off-by-one step window clobbers 0xA5 logical tail at pos 1025": (
        "  if (r >= window_rows) return;",
        "  if (r > window_rows) return;",
        [32800, 73728, 352, 32],
    ),
    "suppress positive mapped writes too": (
        "  const bool mapped = layer < kLayers && dst_page != kPageUnmapped && dst_page < phys_pages;",
        "  const bool mapped = false;",
        [0, 106432, 32, 0],
    ),
    "skip non-state scratch output on unmapped hole step": (
        "  if (t < kScratchWords) {",
        "  if (mapped && t < kScratchWords) {",
        [115056, 106800, 66368, 33216],
    ),
    "uint8 page-index wrap on 256-entry table at pos 65536": (
        "  const uint64_t page_idx = pos >> kPageShift;",
        "  const uint64_t page_idx = (uint8_t)(pos >> kPageShift);",
        [None, None, None, 2],
    ),
    "scan scores unmapped hole finite instead of -INFINITY": (
        "      const uint32_t hole_okey = okey_bits(0xFF800000u);",
        "      const uint32_t hole_okey = okey_bits(0x44000000u);",
        [114688, 106432, None, None],
    ),
    "attend drops high-bit hole mask and reads page 0": (
        "  return (at >> 31) ? -1 : (int32_t)at;",
        "  return (at >> 31) ? (int32_t)(at & 0xFFu) : (int32_t)at;",
        [114945, 106702, 66318, 33166],
    ),
}


def f32(x: float) -> float:
    return _F32_U(_F32_P(x))[0]


def f32_bits(x: float) -> int:
    return _U32_U(_F32_P(x))[0]


def okey_bits(b: int) -> int:
    b &= MASK32
    if (b & 0x7FFFFFFF) == 0:
        return 0x80000000
    if (b & 0x7FFFFFFF) > 0x7F800000:
        return 0
    return (~b) & MASK32 if (b & 0x80000000) else (b | 0x80000000)


def mix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def shuffled(n: int, seed: int) -> list[int]:
    v = list(range(n))
    for i in range(n - 1, 0, -1):
        j = mix64(seed ^ (i << 20)) % (i + 1)
        v[i], v[j] = v[j], v[i]
    return v


BOOST_HOLE = {256, 261, 288, 320, 384, 448, 500, 511}
BOOST_MAPPED = {5, 128, 512, 640, 768, 900, 1023, 1024}


def make_in_row(layer: int, row: int) -> list[float]:
    seed_base = (layer * 8191 + row * 131 + 17) & MASK64

    def signed_dyadic(salt: int, max_mag: int = 31) -> float:
        h = mix64(seed_base ^ (salt * 0x9E3779B97F4A7C15))
        mag = 1 + (h % max_mag)
        sgn = -1 if ((h >> 16) & 1) else 1
        return f32(float(sgn * mag) * 0.125)

    if row in BOOST_HOLE:
        key_vec = [f32(7.5), f32(7.25), f32(7.0)]
        scale_key = f32(2.0)
    elif row in BOOST_MAPPED:
        key_vec = [f32(7.0), f32(6.75), f32(6.5)]
        scale_key = f32(2.0)
    else:
        key_vec = [signed_dyadic(0, 31), signed_dyadic(1, 31), signed_dyadic(2, 31)]
        scale_key = (f32(0.5), f32(1.0), f32(2.0))[(row + layer) % 3]

    k0_mag = 1 + ((layer * 61 + row * 17) % 63)
    k0_sgn = -1 if ((row + layer) & 1) else 1
    kv_k = [
        f32(float(k0_sgn * k0_mag) * 0.125),
        signed_dyadic(4, 63),
        signed_dyadic(5, 63),
        signed_dyadic(6, 63),
    ]
    v0_mag = 1 + ((layer * 53 + row * 29 + 7) % 63)
    v0_sgn = -1 if ((row >> 1) & 1) else 1
    kv_v = [
        f32(float(v0_sgn * v0_mag) * 0.125),
        signed_dyadic(8, 63),
        signed_dyadic(9, 63),
    ]
    scale_kv = (f32(0.5), f32(1.0), f32(2.0))[(row * 3 + layer + 1) % 3]

    if row in (1023, 1024, 1025, 1026):
        q_idx = [f32(4.0), f32(3.5), f32(3.0)]
        hw = f32(1.0 + 0.5 * layer)
    else:
        q_idx = [signed_dyadic(12, 15), signed_dyadic(13, 15), signed_dyadic(14, 15)]
        hw = (f32(0.25), f32(0.5), f32(1.0), f32(2.0))[(row + layer) % 4]

    return [*key_vec, scale_key, *kv_k, *kv_v, scale_kv, *q_idx, hw]


def expected() -> dict[str, bytes]:
    """Independent expected bytes directly from logical positions and masked page sets."""
    rows = [[make_in_row(l, r) for r in range(TOTAL_ROWS)] for l in range(LAYERS)]
    sc = shuffled(PHYS_PAGES, 31)
    inputs = bytearray()
    for l in range(LAYERS):
        for r in range(TOTAL_ROWS):
            inputs += struct.pack("<16f", *rows[l][r])
    inputs += struct.pack("<16I", *(sc + [0] * (16 - len(sc))))

    kv_rec = lambda r_vals: struct.pack("<8f", *r_vals[4:12])
    key_rec = lambda r_vals: struct.pack("<4f", *r_vals[0:4])
    scratch_rec = lambda r_vals: struct.pack(
        "<4f",
        f32(sum(r_vals)),
        f32(f32(sum(r_vals)) * 0.5),
        f32(r_vals[12] * r_vals[15] + r_vals[0]),
        f32(r_vals[8] * r_vals[11] + r_vals[4]),
    )

    def score_key(q_vals: list[float], k_bytes: bytes) -> float:
        k0, k1, k2, sk = struct.unpack("<4f", k_bytes)
        dot = f32(q_vals[12] * k0 + q_vals[13] * k1 + q_vals[14] * k2)
        scaled = f32(dot * sk)
        return f32(q_vals[15] * (scaled if scaled > 0.0 else 0.0))

    def attend_records(sel: list[int], fetch_kv) -> bytes:
        v0 = v1 = v2 = k0 = wt = 0.0
        for idx in range(TOPK):
            rec = fetch_kv(sel[idx])
            if rec is not None:
                vals = struct.unpack("<8f", rec)
                rw = f32(float(TOPK - idx) * 0.25)
                wk = f32(rw * vals[7])
                v0 = f32(v0 + f32(wk * vals[4]))
                v1 = f32(v1 + f32(wk * vals[5]))
                v2 = f32(v2 + f32(wk * vals[6]))
                k0 = f32(k0 + f32(wk * vals[0]))
                wt = f32(wt + rw)
        return struct.pack("<4f", v0, v1, f32(v2 + f32(k0 * 0.5)), wt)

    def topk_positions(layer: int, q_row_idx: int, visible: int, excluded_pages: set[int]) -> list[int]:
        q_in = rows[layer][q_row_idx]
        scored = []
        for p in range(visible):
            if (p // PAGE_TOKENS) in excluded_pages:
                scored.append((okey_bits(0xFF800000), p))
            else:
                scored.append((okey_bits(f32_bits(score_key(q_in, key_rec(rows[layer][p])))), p))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return sorted(p for _, p in scored[:TOPK])

    a5_rec = bytes([GUARD_BYTE]) * 32
    stale_page = bytes([STALE_BYTE]) * (PAGE_TOKENS * 32)
    spare_kv_3 = bytes([GUARD_BYTE]) * (LAYERS * SPARE_PAGES * PAGE_TOKENS * 32)
    spare_key_3 = bytes([GUARD_BYTE]) * (LAYERS * SPARE_PAGES * PAGE_TOKENS * 16)
    tail_511 = bytes([GUARD_BYTE]) * (LAYERS * (CAP_TOKENS - (PREFILL_N + 1)) * 32)

    logical_kv_1 = bytearray()
    phys_hole_1 = bytearray()
    sel_1024 = bytearray()
    attn_post = bytearray()
    sc_steps = bytearray()
    map4_reads = [0, 0]

    for l in range(LAYERS):
        for p in range(CAP_TOKENS):
            logical_kv_1 += a5_rec if (256 <= p < 512 or p >= 1025) else kv_rec(rows[l][p])
        for p in range(256, 512):
            phys_hole_1 += kv_rec(rows[l][p])

        sel_pre_1023 = topk_positions(l, 1023, 1024, set())
        sel_post_1024 = topk_positions(l, 1024, 1025, {HOLE_PAGE})
        sel_hole_261 = topk_positions(l, 1025, 262, {HOLE_PAGE})
        sel_1024 += struct.pack(f"<{TOPK}i", *sel_post_1024)

        fetch_active = lambda p, li=l: None if (p < 0 or p >= CAP_TOKENS or 256 <= p < 512) else kv_rec(rows[li][p])
        attn_post += attend_records(sel_pre_1023, fetch_active)
        attn_post += attend_records(sel_post_1024, fetch_active)
        attn_post += attend_records(sel_hole_261, fetch_active)
        map4_reads[l] = 1 + sum(1 for p in sel_post_1024 if 1024 <= p < 1280)
        for r in range(1024, 1029):
            sc_steps += scratch_rec(rows[l][r])

    rw_counts = struct.pack("<8I", 0, 0, 0, 0, map4_reads[0], 1, map4_reads[1], 1)

    pos_to_src3 = {254: 1029, 255: 1030, 512: 1035, 513: 1036}
    probes3 = (253, 254, 255, 256, 257, 258, 509, 510, 511, 512, 513, 514)
    win_kv3 = b"".join(
        kv_rec(rows[l][pos_to_src3[p]]) if p in pos_to_src3 else a5_rec
        for l in range(LAYERS) for p in probes3
    )
    edge_sel = [254, 255, 256, 257, 510, 511, 512, 513] + [-1] * (TOPK - 8)
    attn3 = b"".join(
        attend_records(edge_sel, lambda p, li=l: kv_rec(rows[li][pos_to_src3[p]]) if p in pos_to_src3 else None)
        for l in range(LAYERS)
    )
    sc3 = b"".join(scratch_rec(rows[l][r]) for l in range(LAYERS) for r in range(1029, 1037))

    pos_to_src4 = {0: 1040, 65534: 1037, 65535: 1038}
    high_kv4 = b"".join(
        kv_rec(rows[l][1040]) + a5_rec + a5_rec + kv_rec(rows[l][1037]) + kv_rec(rows[l][1038]) + a5_rec
        for l in range(LAYERS)
    )
    high_spare_2 = bytes([GUARD_BYTE]) * (LAYERS * 2 * PAGE_TOKENS * 32)
    high_sel = [0, 256, 32768, 65279, 65534, 65535, 65536] + [-1] * (TOPK - 7)
    attn4 = b"".join(
        attend_records(high_sel, lambda p, li=l: kv_rec(rows[li][pos_to_src4[p]]) if p in pos_to_src4 else None)
        for l in range(LAYERS)
    )
    sc4 = b"".join(scratch_rec(rows[l][r]) for l in range(LAYERS) for r in range(1037, 1041))

    return {
        "inputs": bytes(inputs),
        "inorder_hole": bytes(logical_kv_1 + phys_hole_1 + sel_1024 + attn_post + sc_steps),
        "shuffled_spare_guards": (
            spare_kv_3 + spare_key_3 + tail_511 + bytes(sel_1024) + bytes(attn_post)
            + bytes(sc_steps) + bytes(sel_1024) + bytes(attn_post) + rw_counts
        ),
        "boundary_crossing": win_kv3 + stale_page * LAYERS + spare_kv_3 + attn3 + sc3,
        "table_256_high_entry": high_kv4 + high_spare_2 + attn4 + sc4,
    }


def broken(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        sys.exit(f"INVALID_CASE: '{old}' appears {source.count(old)} times")
    return source.replace(old, new, 1)


def build(folder: Path, name: str, source: Path, api_obj: Path, emu_obj: Path) -> Path:
    program = folder / name
    includes = [ROOT / "emu", ROOT / "emu/include"]
    subprocess.run(
        ["g++", *FLAGS, *(f"-I{x}" for x in includes), source, api_obj, emu_obj, "-o", program],
        check=True,
    )
    return program


def capture(program: Path, folder: Path, fill: int, seed: str) -> bytes:
    out = folder / "captured"
    out.unlink(missing_ok=True)
    subprocess.run([program, folder / "inputs", out, str(fill), seed], check=True)
    return out.read_bytes()


def judge(want: dict[str, bytes], runs: list[bytes]):
    total_size = sum(2 * GUARD + sz for _, sz in CASES)
    status, report, wrong = MATCH, [], [[], []]
    if any(len(data) != total_size for data in runs):
        return MISMATCH, ["capture has the wrong total size"], wrong
    at = 0
    for name, sz in CASES:
        frame_len = 2 * GUARD + sz
        parts = [data[at : at + frame_len] for data in runs]
        at += frame_len
        found, lines = compare(want[name], FROZEN[name], *(p[GUARD : GUARD + sz] for p in parts))
        status = max(status, found)
        report += [f"{name}: {line}" for line in lines]
        for run_idx, (part, (fill, _)) in enumerate(zip(parts, RUNS)):
            guard_bytes = bytes([fill]) * GUARD
            whole = guard_bytes + want[name] + guard_bytes
            first = next((b for b in range(frame_len) if part[b] != whole[b]), None)
            wrong[run_idx].append(None if first is None else first - GUARD)
            if part[:GUARD] != guard_bytes or part[GUARD + sz :] != guard_bytes:
                status = max(status, MISMATCH)
                report.append(f"{name}: run {'AB'[run_idx]} writes outside its {sz} payload bytes")
    return status, report, wrong


def main() -> int:
    built = Path(sys.argv[2]).resolve(strict=True) if len(sys.argv) == 3 and sys.argv[1] == "--binary" else None  # by CMake
    if not built and sys.argv[1:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    want = expected()
    for name, data in want.items():
        if hashlib.sha256(data).hexdigest() != FROZEN[name]:
            sys.exit(f"INVALID_CASE: {name} does not match its frozen SHA-256")

    cpp_path = HERE / "paged_hole.cpp"
    cpp_text = cpp_path.read_text()

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "inputs").write_bytes(want["inputs"])
        api_obj = folder / "api.o"
        emu_obj = folder / "cuda_emu.o"
        inc = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
        if not built:
            subprocess.run(["g++", *FLAGS, *inc, "-c", ROOT / "emu/api.cpp", "-o", api_obj], check=True)
            subprocess.run(["g++", *FLAGS, *inc, "-c", ROOT / "emu/cuda_emu.cpp", "-o", emu_obj], check=True)

        def run_case(name: str, src: Path):
            prog = built or build(folder, name, src, api_obj, emu_obj)
            return judge(want, [capture(prog, folder, fill, seed) for fill, seed in RUNS])

        status, report, _ = run_case("paged_hole", cpp_path)
        print("paged_hole (4 cases, 256-entry table, 0xFFFFFFFF hole): " + ("MATCH" if status == MATCH else "MISMATCH"))
        print("  " + "\n  ".join(report))
        if status != MATCH or "--falsify" not in sys.argv:
            return status

        missed = 0
        for i, (name, (old, new, expected_wrong)) in enumerate(FAULTS.items()):
            mut_src = folder / f"fault{i}.cpp"
            mut_src.write_text(broken(cpp_text, old, new))
            status, report, wrong = run_case(f"fault{i}", mut_src)
            right = status == MISMATCH and wrong == [expected_wrong, expected_wrong]
            missed += not right
            print(f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; first wrong bytes {wrong[0]} and {wrong[1]}")
            print("  " + "\n  ".join(report))
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught at the predicted place")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
