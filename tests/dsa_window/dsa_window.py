#!/usr/bin/env python3
"""Run the standalone DSA window vs. single-row score scratch fixture on the CPU emulator.

  dsa_window.py [--sparkplug-root PATH] [--falsify]

Compiles tests/dsa_window/dsa_window.cpp against emu/api.cpp and emu/cuda_emu.cpp alone in a
temporary directory (no adapter, no CMake/core edits, no K11 math claim, no K12, no selector).
Runs twice with distinct pre/post guard fills (0xEE and 0x11), compares all seven launches across
(rows=2, position=3000) and near-end (rows=3, position=25990) at 26000-word stride with 0x7FC01234
untouched tails against frozen SHA-256 literals via tests/frozen_byte_compare.py, verifies bit-exact
agreement between window rows and independent single-row launches, and with --falsify verifies that
eight stride, one-past/one-short valid write, cross-row query, and pre/post guard faults fail at
their exact predeclared byte offsets.
"""
import argparse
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

SPARKPLUG_PIN_COMMIT = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
DSA_RS_REL = "crates/sparkplug-cuda/tests/dsa.rs"
DSA_RS_PIN_BLOB = "2de84ecba4cbdbe2c994b143423f5b1dac4bbe8d"
DSA_RS_PIN_SHA256 = "725f392ecfe3f49f4c846133e7f61827fe233cd7e52ef3e4ceee2ab05bd4691b"

CAPACITY = 26000
STRIDE = 26000
TOPK = 2048
UNSET = 0x7FC01234
UNSET_BYTES = struct.pack("<I", UNSET)

QUERY_ROWS = 4
IDX_HEADS = 4
IDX_DIM = 4
KEY_WORDS = 5

GUARD = 512
FILLS = (0xEE, 0x11)

_F32_P = struct.Struct("<f").pack
_F32_U = struct.Struct("<f").unpack
_U32_U = struct.Struct("<I").unpack

LAUNCHES = (
    ("win_2_3000", 0, 2, 3000, 208000),
    ("alone_2_3000_r0", 0, 1, 3000, 104000),
    ("alone_2_3000_r1", 1, 1, 3001, 104000),
    ("win_3_25990", 0, 3, 25990, 312000),
    ("alone_3_25990_r0", 0, 1, 25990, 104000),
    ("alone_3_25990_r1", 1, 1, 25991, 104000),
    ("alone_3_25990_r2", 2, 1, 25992, 104000),
)

FROZEN = {
    "inputs": "561301b256df7cb9a346075844637c7dd8093c97c568c04b51253125e7cde9ec",
    "win_2_3000": "a19eaef842e0051d80ba54e9ae4239b03051114aae8c2b617f44cbb5cdbef781",
    "alone_2_3000_r0": "9c793738809aa8ea8584814479ed45b7e2a1718f76c30599eb0af92f867f4c2a",
    "alone_2_3000_r1": "d26da040867e20daaa0f6ca98b7bfa5a5b296cd90849b40c7b64a1cff6e44b06",
    "win_3_25990": "336df41fc4a7fe9a430af891989aef5b898422193aec3a703022b324e0bfb88f",
    "alone_3_25990_r0": "2fc1ae03e75f799209927fce56a517662ee9a333e2fae452574bc7bab364ebe7",
    "alone_3_25990_r1": "cff3bdaa750e2a743cd6bf3f455d0b0d92e4d5b15000c4b23255fe224bd1701c",
    "alone_3_25990_r2": "572caf89cee5f0698618e69c184dec477f1f47a9fb3e41affdb4a5f7dd000f09",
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

# Predeclared first differing payload-relative byte per launch:
# [win_2_3000, alone_2_3000_r0, alone_2_3000_r1, win_3_25990, alone_3_25990_r0, alone_3_25990_r1, alone_3_25990_r2].
FAULTS = {
    "wrong_stride_minus_one": (
        "  const uint64_t row_stride = a.scores_stride;",
        "  const uint64_t row_stride = a.scores_stride - 1u;",
        [103996, None, None, 103996, None, None, None],
    ),
    "wrong_stride_plus_one": (
        "  const uint64_t row_stride = a.scores_stride;",
        "  const uint64_t row_stride = a.scores_stride + 1u;",
        [104000, None, None, 104000, None, None, None],
    ),
    "window_row_bleed_one_past_valid": (
        "        if (s < n && c0 + s < vis0 + k) {",
        "        if (s < n) {",
        [12004, None, None, 103964, None, None, None],
    ),
    "one_past_valid_write_all_rows": (
        "    const uint64_t vis0 = base_pos + 1u;",
        "    const uint64_t vis0 = base_pos + 2u;",
        [12004, 12004, 12008, 103964, 103964, 103968, 103972],
    ),
    "one_short_valid_write": (
        "        if (s < n && c0 + s < vis0 + k) {",
        "        if (s < n && c0 + s + 1u < vis0 + k) {",
        [12000, 12000, 12004, 103960, 103960, 103964, 103968],
    ),
    "window_reuses_row0_query": (
        "    const float* qk = q_sm + k * kIdxHeads * kIdxDim;",
        "    const float* qk = q_sm;",
        [104000, None, None, 104000, None, None, None],
    ),
    "pre_guard_underflow": (
        "    float* row_out = a.scores + static_cast<uint64_t>(k) * row_stride + c0;",
        "    float* row_out = (a.scores - 1) + static_cast<uint64_t>(k) * row_stride + c0;",
        [-4, -4, -4, -4, -4, -4, -4],
    ),
    "post_guard_overrun": (
        "  for (size_t i = 0u; i < total_words; ++i) {",
        "  for (size_t i = 0u; i <= total_words; ++i) {",
        [208000, 104000, 104000, 312000, 104000, 104000, 104000],
    ),
}


def f32(x: float) -> float:
    return _F32_U(_F32_P(x))[0]


def f32_bits(x: float) -> int:
    return _U32_U(_F32_P(x))[0]


def verify_sparkplug_pin(sparkplug_root: Path) -> None:
    head = subprocess.check_output(
        ["git", "-C", str(sparkplug_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != SPARKPLUG_PIN_COMMIT:
        sys.exit(f"INVALID_CASE: sparkplug HEAD is {head}, expected {SPARKPLUG_PIN_COMMIT}")
    dsa_path = sparkplug_root / DSA_RS_REL
    raw = dsa_path.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    digest = hashlib.sha256(raw).hexdigest()
    if blob != DSA_RS_PIN_BLOB or digest != DSA_RS_PIN_SHA256:
        sys.exit(f"INVALID_CASE: {DSA_RS_REL} blob={blob} sha256={digest} did not match pin")


def make_key(p: int) -> tuple[float, float, float, float, float]:
    scale = (0.5, 1.0, 2.0)[p % 3]
    inv_s = 1.0 / scale
    u_p = 2 * ((p * 13 + 3) & 31) + 1
    return (
        f32(256.0 * inv_s),
        f32(float((p >> 8) + 1) * 0.25 * inv_s),
        f32(float((p & 0xFF) + 1) * (1.0 / 64.0) * inv_s),
        f32(float(u_p) * inv_s),
        f32(scale),
    )


def make_query(q: int) -> tuple[list[tuple[float, float, float, float]], tuple[float, float, float, float]]:
    q_heads = [
        (f32(1.0), f32(float(q + 1) * 0.5), f32(1.0), f32(0.0)),
        (f32(-0.0625), f32(1.0), f32(-2.0), f32(0.0)),
        (f32(0.0), f32(0.0), f32(float(q + 1)), f32(0.25)),
        (f32(0.0), f32(0.0), f32(0.0), f32(float(2 * q + 1))),
    ]
    hw = (f32(1.0), f32(float(q + 1) * 0.25), f32(0.5), f32(1.0 / 32768.0))
    return q_heads, hw


def expected() -> dict[str, bytes]:
    """Independent scalar FP32 oracle with 26000-word stride and 0x7FC01234 tail."""
    keys = [make_key(p) for p in range(CAPACITY)]
    queries = [make_query(q) for q in range(QUERY_ROWS)]

    def score_one(q: int, p: int) -> float:
        kp = keys[p]
        scale = kp[4]
        q_heads, hw = queries[q]
        score = 0.0
        for h in range(IDX_HEADS):
            qh = q_heads[h]
            dot = f32(qh[0] * kp[0])
            dot = f32(qh[1] * kp[1] + dot)
            dot = f32(qh[2] * kp[2] + dot)
            dot = f32(qh[3] * kp[3] + dot)
            scaled = f32(dot * scale)
            relu = scaled if scaled > 0.0 else 0.0
            score = f32(score + f32(hw[h] * relu))
        bits = f32_bits(score)
        if bits == UNSET or (bits & 1) != 1:
            sys.exit(f"INVALID_CASE: non-distinguishable score at q={q}, p={p}")
        return score

    inputs = bytearray()
    for kp in keys:
        inputs += struct.pack(f"<{KEY_WORDS}f", *kp)
    for q_heads, _ in queries:
        for qh in q_heads:
            inputs += struct.pack(f"<{IDX_DIM}f", *qh)
    for _, hw in queries:
        inputs += struct.pack(f"<{IDX_HEADS}f", *hw)

    def row_bytes(q: int, pos: int) -> bytes:
        vis = pos + 1
        if not (TOPK < vis <= STRIDE <= CAPACITY):
            sys.exit(f"INVALID_CASE: out-of-range visibility {vis}")
        out = bytearray()
        for p in range(vis):
            out += _F32_P(score_one(q, p))
        out += UNSET_BYTES * (STRIDE - vis)
        return bytes(out)

    r_0_3000 = row_bytes(0, 3000)
    r_1_3001 = row_bytes(1, 3001)
    r_0_25990 = row_bytes(0, 25990)
    r_1_25991 = row_bytes(1, 25991)
    r_2_25992 = row_bytes(2, 25992)

    return {
        "inputs": bytes(inputs),
        "win_2_3000": r_0_3000 + r_1_3001,
        "alone_2_3000_r0": r_0_3000,
        "alone_2_3000_r1": r_1_3001,
        "win_3_25990": r_0_25990 + r_1_25991 + r_2_25992,
        "alone_3_25990_r0": r_0_25990,
        "alone_3_25990_r1": r_1_25991,
        "alone_3_25990_r2": r_2_25992,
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


def capture(program: Path, folder: Path, fill: int) -> bytes:
    out = folder / "captured"
    out.unlink(missing_ok=True)
    subprocess.run([program, folder / "inputs", out, str(fill)], check=True)
    return out.read_bytes()


def verify_window_and_tails(payloads_by_name: dict[str, bytes]) -> list[str]:
    """Verify window rows equal independent single rows and 0x7FC01234 tails are intact."""
    row_bytes_len = STRIDE * 4
    checks = []
    if payloads_by_name["win_2_3000"] != (
        payloads_by_name["alone_2_3000_r0"] + payloads_by_name["alone_2_3000_r1"]
    ):
        raise ValueError("rows=2 pos=3000 window differs from concatenated single rows")
    if payloads_by_name["win_3_25990"] != (
        payloads_by_name["alone_3_25990_r0"]
        + payloads_by_name["alone_3_25990_r1"]
        + payloads_by_name["alone_3_25990_r2"]
    ):
        raise ValueError("rows=3 pos=25990 window differs from concatenated single rows")

    for name, _, rows, pos, _ in LAUNCHES:
        buf = payloads_by_name[name]
        for r in range(rows):
            row = buf[r * row_bytes_len : (r + 1) * row_bytes_len]
            vis = pos + r + 1
            scored = sum(1 for i in range(0, row_bytes_len, 4) if row[i : i + 4] != UNSET_BYTES)
            tail = row[vis * 4 :]
            if scored != vis or tail != UNSET_BYTES * (STRIDE - vis):
                raise ValueError(
                    f"{name} row {r}: scored={scored} expected={vis}, tail intact={tail == UNSET_BYTES * (STRIDE - vis)}"
                )
        checks.append(f"{name}: {rows}x{STRIDE} words, valid={pos + 1}..{pos + rows}, tail=0x7FC01234 intact")
    return checks


def judge(want: dict[str, bytes], runs: list[bytes]):
    total_size = sum(2 * GUARD + sz for _, _, _, _, sz in LAUNCHES)
    status, report, wrong = MATCH, [], [[], []]
    if any(len(data) != total_size for data in runs):
        return MISMATCH, ["capture has the wrong total size"], wrong, [None, None]
    at = 0
    extracted = [{}, {}]
    for name, _, _, _, sz in LAUNCHES:
        frame_len = 2 * GUARD + sz
        parts = [data[at : at + frame_len] for data in runs]
        at += frame_len
        for run_idx in range(2):
            extracted[run_idx][name] = parts[run_idx][GUARD : GUARD + sz]
        found, lines = compare(want[name], FROZEN[name], *(p[GUARD : GUARD + sz] for p in parts))
        status = max(status, found)
        report += [f"{name}: {line}" for line in lines]
        for run_idx, (part, fill) in enumerate(zip(parts, FILLS)):
            guard_bytes = bytes([fill]) * GUARD
            whole = guard_bytes + want[name] + guard_bytes
            first = next((b for b in range(frame_len) if part[b] != whole[b]), None)
            wrong[run_idx].append(None if first is None else first - GUARD)
            if part[:GUARD] != guard_bytes or part[GUARD + sz :] != guard_bytes:
                status = max(status, MISMATCH)
                report.append(f"{name}: run {'AB'[run_idx]} writes outside its {sz} payload bytes")
    return status, report, wrong, extracted


def main() -> int:
    if sys.byteorder != "little":
        sys.exit("INVALID_CASE: requires a little-endian host")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparkplug-root", type=Path, help="Optional clean Sparkplug checkout at eff3b1e1")
    parser.add_argument("--falsify", action="store_true", help="Compile and verify all 8 predeclared faults")
    args = parser.parse_args()

    if args.sparkplug_root is not None:
        verify_sparkplug_pin(args.sparkplug_root.resolve(strict=True))

    want = expected()
    for name, data in want.items():
        if hashlib.sha256(data).hexdigest() != FROZEN[name]:
            sys.exit(f"INVALID_CASE: {name} does not match its frozen SHA-256")

    cpp_path = HERE / "dsa_window.cpp"
    cpp_text = cpp_path.read_text()

    with tempfile.TemporaryDirectory(prefix="dsa-window-") as d:
        folder = Path(d)
        (folder / "inputs").write_bytes(want["inputs"])
        api_obj = folder / "api.o"
        emu_obj = folder / "cuda_emu.o"
        inc = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
        subprocess.run(["g++", *FLAGS, *inc, "-c", ROOT / "emu/api.cpp", "-o", api_obj], check=True)
        subprocess.run(["g++", *FLAGS, *inc, "-c", ROOT / "emu/cuda_emu.cpp", "-o", emu_obj], check=True)

        def run_case(bin_name: str, src: Path):
            prog = build(folder, bin_name, src, api_obj, emu_obj)
            return judge(want, [capture(prog, folder, fill) for fill in FILLS])

        status, report, _, extracted = run_case("dsa_window", cpp_path)
        print(
            "dsa_window (rows=2@3000, rows=3@25990, stride=26000, tail=0x7FC01234): "
            + ("MATCH" if status == MATCH else "MISMATCH")
        )
        print("  " + "\n  ".join(report))
        if status != MATCH:
            return status

        for run_idx, label in enumerate(("run A (0xEE)", "run B (0x11)")):
            tail_lines = verify_window_and_tails(extracted[run_idx])
            if run_idx == 0:
                print("  window==alone & tail invariants (" + label + " & run B):")
                print("    " + "\n    ".join(tail_lines))

        if not args.falsify:
            return MATCH

        missed = 0
        for i, (name, (old, new, expected_wrong)) in enumerate(FAULTS.items()):
            mut_src = folder / f"fault{i}.cpp"
            mut_src.write_text(broken(cpp_text, old, new))
            status, report, wrong, _ = run_case(f"fault{i}", mut_src)
            right = status == MISMATCH and wrong == [expected_wrong, expected_wrong]
            missed += not right
            print(
                f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; "
                f"predicted {expected_wrong}, observed {wrong[0]} and {wrong[1]}"
            )
            print("  " + "\n  ".join(report))
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught at the predicted place")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
