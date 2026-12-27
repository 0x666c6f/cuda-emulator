#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify post-identity BF16 clamped ReLU^2 activation and guarded stores on the CPU emulator."""

import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CONSUMER_PIN = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
PREFILL_RS_PATH = "crates/sparkplug-cuda/tests/prefill.rs"
PREFILL_RS_BLOB = "9cf141e3177866b541a87a9e66e688b3fde64b50"
CONSUMER_SHA256 = {
    PREFILL_RS_PATH: "74e147767d78783c6d18113f6c89ee457a06386e6481c2b10ab1b2349dd9f8ef",
    "crates/sparkplug-cuda/kernels/common.cuh": "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    "crates/sparkplug-cuda/kernels/k03_linear.cu": "7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6",
    "crates/sparkplug-core/src/numerics.rs": "ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253",
}

OUTER_GUARD = 128
AFTER_GUARD = 4
LEFT_IN_GUARD = b"\xd3" * OUTER_GUARD
RIGHT_IN_GUARD = b"\xc7" * OUTER_GUARD
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
U16 = struct.Struct("<H")
F32_INF_THRESHOLD = float.fromhex("0x1.ffffffp+127")

# Start with clamp = 1.0, then the remaining ten clamps from tests/prefill.rs line 221.
CLAMPS = (1.0, 0.5, 2.0, 4.0, 8.0, 10.0, 16.0, 32.0, 64.0, 128.0, 256.0)

# Frozen pre-run SHA-256 digests computed from pure IEEE-754 bit rules, never from emulator output.
FROZEN_INPUT_SHA256 = "d5ba55fedffd424e7fcc8b6e3166fe8cfbb95b9e43083e5eab2ae2df64e39525"
FROZEN_CLEAN_SHA256 = {
    1.0: "197ce218a342d1fa10054ec866e1aa147d5531b4b8b9a1caffb9e197651dcde6",
    0.5: "7f7358c6a8645ba9991c997a80ec8bb408e4b8d0e0de7598bacaa102ac281c3d",
    2.0: "a9d5080e729007e116f25b10efc07a9a0c200ad0948d1c4f8cfa5edb6e045e2d",
    4.0: "a2b85ec6cbf4dcbf679ebecf86f303935c26b98f0b7b9af4111262f894e32133",
    8.0: "984b5755b5cf22e7bd189248505dd0b957f79e7b8d35f89e2f672488b5e57caf",
    10.0: "820a79c80f10866c1bf0d6bc87add95eecafcb21985b644a4f8dbaa5d352f8ad",
    16.0: "42c8cab5a885835b75625c03c3ad7de077dd630f674ab81bd70547b1cd8f7891",
    32.0: "6bbf55d647f3afbc093588aa2b281b942208b63fb623694932baf9c0c7ccf12f",
    64.0: "1d06d6f2d36f89f6aa3359a2785438053ede20acc079a3615ac7713b9728f73c",
    128.0: "3586aabd9f04f67e724ac6e75ce4d6f2631650587170f4084c47fe5f90ad0ce1",
    256.0: "922544b5bb799d7782704777bcdeba8cb063b93062131de40dc56f656810d288",
}

# Frozen wrong-rounding negative control: final BF16 store RTZ truncation at clamp = 1.0.
FROZEN_RTZ_SHA256 = "ff10204ab6fc3308211fdb7fc0f58e0d3f0e4d96e22d83ffd8ffa12450054482"
FROZEN_RTZ_DIFF_WORDS = 3806
FROZEN_RTZ_DIFF_BYTES = 3870
FROZEN_RTZ_FIRST_WORD = 0x1E01  # word index 7681 (row 7, col 513)
FROZEN_RTZ_FIRST_BYTE = 15362
FROZEN_RTZ_WANT_BYTE = 0x01
FROZEN_RTZ_GOT_BYTE = 0x00

# Unmapped 16-word special-value probe: +-0, +-min subnormal, -max finite, -Inf, +Inf, +1, 8 NaNs.
PROBE_INPUT_WORDS = (
    0x0000, 0x8000, 0x0001, 0x8001,
    0xFF7F, 0xFF80, 0x7F80, 0x3F80,
    0x7F81, 0x7FBF, 0x7FC0, 0x7FC1,
    0x7FFF, 0xFF81, 0xFFC0, 0xFFFF,
)
FROZEN_PROBE_HEX = "000000000000000000000000803f153f00000000000000000000000000000000"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def f32(val):
    if math.isnan(val):
        return float("nan")
    if math.isinf(val) or abs(val) >= F32_INF_THRESHOLD:
        return math.copysign(math.inf, val)
    return F32.unpack(F32.pack(val))[0]


def u32_of_f32(val):
    return U32.unpack(F32.pack(val))[0]


def bf16_to_f32(word):
    return F32.unpack(U32.pack((word & 0xFFFF) << 16))[0]


def f32_to_bf16_rne(val):
    bits = u32_of_f32(val)
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ((bits >> 16) | 0x0040) & 0xFFFF
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def f32_to_bf16_rtz(val):
    bits = u32_of_f32(val)
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    return (bits >> 16) & 0xFFFF


def round_bf16(val):
    return bf16_to_f32(f32_to_bf16_rne(val))


def oracle_word(word, scale, store_rtz=False):
    x = bf16_to_f32(word)
    if math.isnan(x):
        return 0x0000
    sf = f32(scale)
    u = f32(x / sf)
    t = f32(math.tanh(u)) if math.isfinite(u) else math.copysign(1.0, u)
    c = round_bf16(f32(sf * t))
    r = c if c > 0.0 else 0.0
    sq = f32(r * r)
    return f32_to_bf16_rtz(sq) if store_rtz else f32_to_bf16_rne(round_bf16(sq))


def build_oracle():
    input_words = [0 if (v & 0x7F80) == 0x7F80 else v for v in range(65536)]
    input_bytes = b"".join(U16.pack(w) for w in input_words)
    require(sha256(input_bytes) == FROZEN_INPUT_SHA256, "mapped BF16 input digest mismatch")

    clean_expected = {}
    for scale in CLAMPS:
        # Independent exploitation: negative and +0.0 words always produce 0x0000; compute unique words once.
        table = [oracle_word(w, scale, False) for w in input_words]
        payload = b"".join(U16.pack(w) for w in table)
        require(sha256(payload) == FROZEN_CLEAN_SHA256[scale], f"oracle digest mismatch for clamp {scale}")
        max_val = max(bf16_to_f32(w) for w in table)
        require(max_val == scale * scale, f"clamp {scale}: max {max_val} != {scale * scale}")
        clean_expected[scale] = payload

    rtz_words = [oracle_word(w, 1.0, True) for w in input_words]
    rtz_payload = b"".join(U16.pack(w) for w in rtz_words)
    require(sha256(rtz_payload) == FROZEN_RTZ_SHA256, "RTZ control oracle digest mismatch")

    clean_1 = clean_expected[1.0]
    diff_bytes = [i for i in range(len(clean_1)) if clean_1[i] != rtz_payload[i]]
    diff_words = [i for i in range(65536) if clean_1[2 * i : 2 * i + 2] != rtz_payload[2 * i : 2 * i + 2]]
    require(
        len(diff_words) == FROZEN_RTZ_DIFF_WORDS
        and len(diff_bytes) == FROZEN_RTZ_DIFF_BYTES
        and diff_words[0] == FROZEN_RTZ_FIRST_WORD
        and diff_bytes[0] == FROZEN_RTZ_FIRST_BYTE
        and clean_1[FROZEN_RTZ_FIRST_BYTE] == FROZEN_RTZ_WANT_BYTE
        and rtz_payload[FROZEN_RTZ_FIRST_BYTE] == FROZEN_RTZ_GOT_BYTE,
        "frozen RTZ mismatch signature changed",
    )

    probe_in = b"".join(U16.pack(w) for w in PROBE_INPUT_WORDS)
    probe_out = b"".join(U16.pack(oracle_word(w, 1.0, False)) for w in PROBE_INPUT_WORDS)
    require(probe_out.hex() == FROZEN_PROBE_HEX, "special-value probe oracle changed")
    return input_bytes, clean_expected, rtz_payload, probe_in, probe_out


def verify_consumer_checkout(sparkplug_root):
    head = subprocess.check_output(
        ["git", "-C", str(sparkplug_root), "rev-parse", "HEAD"], text=True, timeout=10
    ).strip()
    require(head == CONSUMER_PIN, f"expected consumer HEAD {CONSUMER_PIN}, got {head}")
    for rel, want_sha in CONSUMER_SHA256.items():
        data = (sparkplug_root / rel).read_bytes()
        require(sha256(data) == want_sha, f"consumer SHA-256 mismatch for {rel}")
        if rel == PREFILL_RS_PATH:
            require(git_blob_sha1(data) == PREFILL_RS_BLOB, "tests/prefill.rs blob mismatch")
    print(f"verified read-only consumer pin {CONSUMER_PIN[:12]} and prefill.rs blob {PREFILL_RS_BLOB[:12]}")


def read_frame(stream, label, before, fill, payload_len):
    left_len = OUTER_GUARD + before
    right_len = AFTER_GUARD + OUTER_GUARD
    total = left_len + payload_len + right_len
    frame = stream.read(total)
    require(len(frame) == total, f"{label}: truncated frame ({len(frame)} != {total})")
    want_left = bytes([fill]) * left_len
    want_right = bytes([fill]) * right_len
    require(frame[:left_len] == want_left, f"{label}: leading guard (128+{before}) corrupted")
    require(frame[-right_len:] == want_right, f"{label}: trailing guard (4+128) corrupted")
    return frame[left_len : left_len + payload_len]


def expect_equal(label, got, want):
    if got != want:
        first = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        raise ValueError(
            f"{label}: mismatch at payload byte {first} (word {first // 2:#06x}): "
            f"want 0x{want[first]:02x}, got 0x{got[first]:02x}"
        )


def main(argv):
    require(sys.byteorder == "little", "requires a little-endian host")
    if len(argv) > 2:
        raise SystemExit("usage: python3 -IB tests/bf16_relu2/check.py [SPARKPLUG_ROOT]")
    if len(argv) == 2:
        verify_consumer_checkout(Path(argv[1]).resolve(strict=True))

    input_bytes, clean_expected, rtz_payload, probe_in, probe_out = build_oracle()
    stdin_payload = (
        LEFT_IN_GUARD + input_bytes + RIGHT_IN_GUARD + LEFT_IN_GUARD + probe_in + RIGHT_IN_GUARD
    )

    cxx = os.environ.get("CXX", "g++")
    with tempfile.TemporaryDirectory(prefix="bf16-relu2-") as tmp_str:
        tmp = Path(tmp_str)
        binary = tmp / "bf16_relu2_launch"
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-strict-aliasing",
                "-U_FORTIFY_SOURCE",
                "-fno-extern-tls-init",
                "-ffp-contract=off",
                "-Iemu",
                "-Iemu/include",
                "emu/api.cpp",
                "emu/cuda_emu.cpp",
                "tests/bf16_relu2/launch.cpp",
                "-o",
                str(binary),
            ],
            cwd=ROOT,
            check=True,
            timeout=60,
        )
        with tempfile.TemporaryFile(dir=tmp) as out_stream:
            subprocess.run([str(binary)], input=stdin_payload, stdout=out_stream, check=True, timeout=60)
            out_stream.seek(0)

            # 1. Clamp = 1.0 across both fills (0xA5, 0x5A) and both offsets (8, 4).
            want_1 = clean_expected[1.0]
            for fill in (0xA5, 0x5A):
                fast = read_frame(out_stream, f"clamp=1.0 fill=0x{fill:02x} before=8", 8, fill, len(want_1))
                general = read_frame(out_stream, f"clamp=1.0 fill=0x{fill:02x} before=4", 4, fill, len(want_1))
                expect_equal(f"clamp=1.0 fill=0x{fill:02x} fast vs general", fast, general)
                expect_equal(f"clamp=1.0 fill=0x{fill:02x} vs oracle", fast, want_1)
            print(f"PASS clamp=1.0 fills=0xa5,0x5a offsets=8,4 sha256={FROZEN_CLEAN_SHA256[1.0]}")

            # 2. Remaining ten clamps across both offsets (8, 4).
            for scale in CLAMPS[1:]:
                want = clean_expected[scale]
                fast = read_frame(out_stream, f"clamp={scale} before=8", 8, 0xA5, len(want))
                general = read_frame(out_stream, f"clamp={scale} before=4", 4, 0xA5, len(want))
                expect_equal(f"clamp={scale} fast vs general", fast, general)
                expect_equal(f"clamp={scale} vs oracle", fast, want)
                print(f"PASS clamp={scale:g} offsets=8,4 max={scale * scale:g} sha256={FROZEN_CLEAN_SHA256[scale]}")

            # 3. Frozen discriminating wrong-rounding control (store-rtz at clamp = 1.0).
            for before in (8, 4):
                got_rtz = read_frame(out_stream, f"store-rtz before={before}", before, 0xA5, len(want_1))
                diffs = [i for i in range(len(want_1)) if want_1[i] != got_rtz[i]]
                require(
                    len(diffs) == FROZEN_RTZ_DIFF_BYTES
                    and diffs[0] == FROZEN_RTZ_FIRST_BYTE
                    and want_1[FROZEN_RTZ_FIRST_BYTE] == FROZEN_RTZ_WANT_BYTE
                    and got_rtz[FROZEN_RTZ_FIRST_BYTE] == FROZEN_RTZ_GOT_BYTE,
                    f"store-rtz before={before}: unexpected mismatch signature",
                )
                expect_equal(f"store-rtz before={before} predicted payload", got_rtz, rtz_payload)
            print(
                f"REJECTED store-rtz offsets=8,4 words_diff={FROZEN_RTZ_DIFF_WORDS} "
                f"bytes_diff={FROZEN_RTZ_DIFF_BYTES} first_byte={FROZEN_RTZ_FIRST_BYTE} "
                f"(word=0x{FROZEN_RTZ_FIRST_WORD:04x} want=0x{FROZEN_RTZ_WANT_BYTE:02x} got=0x{FROZEN_RTZ_GOT_BYTE:02x}) "
                f"sha256={FROZEN_RTZ_SHA256}"
            )

            # 4. Direct 1x16 unmapped special-value probe at clamp = 1.0.
            probe_fast = read_frame(out_stream, "special-probe before=8", 8, 0xA5, len(probe_out))
            probe_gen = read_frame(out_stream, "special-probe before=4", 4, 0xA5, len(probe_out))
            expect_equal("special-probe fast vs general", probe_fast, probe_gen)
            expect_equal("special-probe vs oracle", probe_fast, probe_out)
            print(f"PASS special-probe offsets=8,4 hex={probe_fast.hex()}")

            require(out_stream.read(1) == b"", "unexpected extra trailing bytes on stdout")

    print("bf16_relu2: all 11 clamps x 2 offsets, special probe, guards and frozen RTZ control passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
