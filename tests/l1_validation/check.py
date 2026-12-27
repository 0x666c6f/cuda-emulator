#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the pinned spk_m2_draft_head_screen host validation prefix on CPU.

Sole target test ID: m2_l1::malformed_calls_are_rejected.

Usage:
  python3 -IB tests/l1_validation/check.py SPARKPLUG_ROOT

Reads a pinned read-only Sparkplug checkout at eff3b1e1, extracts the verbatim
host validation prefix from crates/sparkplug-cuda/kernels/l1_draft_screen.cu
immediately before compute setup (`ScreenP sp = {};`), isolates it with a
counted compute-boundary success marker, compiles the baseline and one
predicted weakened guard control (`drop_x_align_guard`) sequentially, and
compares dual-fill (0xEE, 0x11) captures against independently frozen outcomes.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SPARKPLUG_HEAD = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
SPARKPLUG_TREE = "87f1518fa411f0170a2ec5d301c56be7af2359c8"

# Exact Sparkplug pins: path -> (git blob SHA-1, file SHA-256).
PINS = {
    "crates/sparkplug-cuda/tests/m2_l1.rs": (
        "efa3eae9e59397609e638309af8bad26f8df6335",
        "43a75d3672aba0ffbeea359b14089cfd6b316f344e17dbebf4bd40eef2dcb67e",
    ),
    "crates/sparkplug-cuda/kernels/l1_draft_screen.cu": (
        "a82362cca8cb98c35ea1010a0124002f45c0a33b",
        "971afb018c5bc2c5c02a2b7d47e072c4a074c33b17f4ea9d3e6f2dcbd7f2e474",
    ),
    "crates/sparkplug-cuda/kernels/head_rescore.cuh": (
        "88f74e854349e9b4788f7865f378aa987c913158",
        "c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95",
    ),
    "crates/sparkplug-cuda/include/sparkplug_m2.h": (
        "4d19232d17fe61fc1ffb8d0df14222875ec7f711",
        "8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37",
    ),
    "crates/sparkplug-cuda/include/sparkplug_cuda.h": (
        "53dc3b5d568a7fd207349b98ce138fe1fef57589",
        "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    ),
    "crates/sparkplug-cuda/kernels/common.cuh": (
        "2c79fd93b7a66a3aaa7be7acba1f725ba1280df0",
        "22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0",
    ),
    "crates/sparkplug-cuda/shim/rt_internal.h": (
        "d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0",
        "1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02",
    ),
    "crates/sparkplug-cuda/src/device.rs": (
        "8227ecd9b9fc67d6976c9759db02329796a08bfb",
        "3e077bb5b5493c93eb20214e40c689fb3efd847bc77ee0b5f87ac521cd67be54",
    ),
    "crates/sparkplug-cuda/src/step_graph/ffi.rs": (
        "964ffbf9f5713428e036dd3153f76cf72957aca1",
        "525a61f0e064459685d6ac7f1ccd5615e0dd6d7a0ae54a1d495684469c2958fe",
    ),
}

# Exact 18 malformed Rust vector lines from m2_l1::malformed_calls_are_rejected.
EXPECTED_RUST_MALFORMED_LINES = [
    '(SpkHeadArgs { ops: SPK_HEAD_FULL | SPK_HEAD_ARGMAX, ..ok }, "the full head"),',
    '(SpkHeadArgs { ops: SPK_HEAD_SCREEN | SPK_HEAD_FULL, ..ok }, "the screen with the full head"),',
    '(SpkHeadArgs { rows: 5, ..ok }, "too many rows"),',
    '(SpkHeadArgs { rows: 0, ..ok }, "no rows"),',
    '(SpkHeadArgs { cap: 513, ..ok }, "cap over the limit"),',
    '(SpkHeadArgs { cap: 0, ..ok }, "no cap"),',
    '(SpkHeadArgs { margin: -1.0, ..ok }, "a negative margin"),',
    '(SpkHeadArgs { margin: f32::NAN, ..ok }, "a NaN margin"),',
    '(SpkHeadArgs { margin: f32::INFINITY, ..ok }, "an infinite margin"),',
    '(SpkHeadArgs { approx: 0, ..ok }, "no approx scratch"),',
    '(SpkHeadArgs { cand_ids: 0, ..ok }, "no candidate ids"),',
    '(SpkHeadArgs { row_sel: SPK_ROWS_COMMIT, ..ok }, "a row selection"),',
    '(SpkHeadArgs { q2_codes: SpkWeight { bytes: 16, ..ok.q2_codes }, ..ok }, "short Q2 codes"),',
    '(SpkHeadArgs { q2_params: SpkWeight { format: 0, ..ok.q2_params }, ..ok }, "parameters of another format"),',
    '(SpkHeadArgs { head: SpkWeight { format: TensorFormat::RawBf16 as u32, ..ok.head }, ..ok }, "a head that is not INT4"),',
    '(SpkHeadArgs { head: SpkWeight { stride_bytes: ok.head.stride_bytes + 128, ..ok.head }, ..ok }, "a padded tile stride"),',
    '(SpkHeadArgs { head: SpkWeight { n: 72, ..ok.head }, ..ok }, "rows not in sixteens"),',
    '(SpkHeadArgs { head: SpkWeight { k: 96, ..ok.head }, ..ok }, "columns not in sixty-fours"),',
]

SPK_OK = 0
SPK_E_UNSUPPORTED = 2
SPK_E_INVALID = 4
VALID_GEOMETRY = [64, 64, 1, 8, 4, 2, 1, 640, 1024, 256, 1]
FILLS = (0xEE, 0x11)

# Independently frozen expected outcomes for the 21 calls of m2_l1::malformed_calls_are_rejected:
# (case_name, status, marker_delta, marker_total, geometry, expected_err)
EXPECTED_BASELINE = [
    ("valid_before", SPK_OK, 1, 1, VALID_GEOMETRY, ""),
    ("ops_full_argmax", SPK_E_INVALID, 0, 1, None, "L1: ops must ask for the screen and not for the full head"),
    ("ops_screen_and_full", SPK_E_INVALID, 0, 1, None, "L1: ops must ask for the screen and not for the full head"),
    ("rows_5", SPK_E_INVALID, 0, 1, None, "L1: 5 rows (0 per entry), cap 8 (1..=4 rows of one entry, cap 1..=512, all rows)"),
    ("rows_0", SPK_E_INVALID, 0, 1, None, "L1: 0 rows (0 per entry), cap 8 (1..=4 rows of one entry, cap 1..=512, all rows)"),
    ("cap_513", SPK_E_INVALID, 0, 1, None, "L1: 1 rows (0 per entry), cap 513 (1..=4 rows of one entry, cap 1..=512, all rows)"),
    ("cap_0", SPK_E_INVALID, 0, 1, None, "L1: 1 rows (0 per entry), cap 0 (1..=4 rows of one entry, cap 1..=512, all rows)"),
    ("margin_neg1", SPK_E_INVALID, 0, 1, None, "L1: margin -1"),
    ("margin_nan", SPK_E_INVALID, 0, 1, None, "L1: margin nan"),
    ("margin_inf", SPK_E_INVALID, 0, 1, None, "L1: margin inf"),
    ("approx_null", SPK_E_INVALID, 0, 1, None, "L1: needs x, the approx scratch, the candidate buffers and an output"),
    ("cand_ids_null", SPK_E_INVALID, 0, 1, None, "L1: needs x, the approx scratch, the candidate buffers and an output"),
    ("row_sel_commit", SPK_E_INVALID, 0, 1, None, "L1: 1 rows (0 per entry), cap 8 (1..=4 rows of one entry, cap 1..=512, all rows)"),
    ("q2_codes_short", SPK_E_INVALID, 0, 1, None, "L1: the Q2 tensors do not match the head's shape"),
    ("q2_params_bad_format", SPK_E_INVALID, 0, 1, None, "L1: needs an INT4-g32 head and its Q2 codes and parameters"),
    ("head_raw_bf16", SPK_E_INVALID, 0, 1, None, "L1: needs an INT4-g32 head and its Q2 codes and parameters"),
    ("head_padded_stride", SPK_E_INVALID, 0, 1, None, "L1: the head tensor does not match its shape"),
    ("head_n_72", SPK_E_INVALID, 0, 1, None, "L1: head [72 x 64] (rows in 16s up to 65536, columns in 64s up to 4096)"),
    ("head_k_96", SPK_E_INVALID, 0, 1, None, "L1: head [64 x 96] (rows in 16s up to 65536, columns in 64s up to 4096)"),
    ("x_misaligned_plus2", SPK_E_UNSUPPORTED, 0, 1, None, "L1: the head and Q2 codes must be 16-byte aligned, every other buffer 4-byte aligned"),
    ("valid_after", SPK_OK, 1, 2, VALID_GEOMETRY, ""),
]

# Predicted weakened guard control (`drop_x_align_guard`): removes `!aligned(a->x, 4) || `.
# Only index 19 (`x_misaligned_plus2`) leaks into the compute-boundary marker, shifting
# marker_total at index 19 (1 -> 2) and index 20 (2 -> 3); all 18 Invalid vectors stay rejected.
EXPECTED_WEAKENED = [
    ("x_misaligned_plus2", SPK_OK, 1, 2, VALID_GEOMETRY, "") if row[0] == "x_misaligned_plus2"
    else ("valid_after", SPK_OK, 1, 3, VALID_GEOMETRY, "") if row[0] == "valid_after"
    else row
    for row in EXPECTED_BASELINE
]

FROZEN_BASELINE_SHA256 = "d722ee923335f3cdd72556cf526a75be6ac694b902444438937c3eaa95f74a6b"
FROZEN_WEAKENED_SHA256 = "eec97a9f6007500d875656641926e0f02ee86065414d5539ed3745fdcaf6cfbe"

WEAKENED_GUARD_NAME = "drop_x_align_guard"
WEAKENED_GUARD_OLD = "!aligned(a->x, 4) || "
WEAKENED_GUARD_NEW = ""

# Emulator build flags matching CMakeLists.txt.
FLAGS = [
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-fno-strict-aliasing",
    "-U_FORTIFY_SOURCE",
    "-fno-extern-tls-init",
    "-ffp-contract=off",
]


def render_expected(rows):
    lines = []
    for index, (name, status, marker_delta, marker_total, geometry, err) in enumerate(rows):
        record = {
            "index": index,
            "case": name,
            "status": status,
            "marker_delta": marker_delta,
            "marker_total": marker_total,
            "launches_delta": 0,
            "payload_writes": 0,
            "guard_writes": 0,
            "args_mutated": 0,
            "geometry": geometry,
            "err": err,
        }
        lines.append(json.dumps(record, separators=(",", ":")))
    return ("\n".join(lines) + "\n").encode("utf-8")


def verify_frozen_oracle():
    baseline_bytes = render_expected(EXPECTED_BASELINE)
    weakened_bytes = render_expected(EXPECTED_WEAKENED)
    if hashlib.sha256(baseline_bytes).hexdigest() != FROZEN_BASELINE_SHA256:
        raise SystemExit("INVALID_CASE: frozen baseline oracle digest mismatch")
    if hashlib.sha256(weakened_bytes).hexdigest() != FROZEN_WEAKENED_SHA256:
        raise SystemExit("INVALID_CASE: frozen weakened-control oracle digest mismatch")
    diff_indices = [
        i for i, (a, b) in enumerate(zip(EXPECTED_BASELINE, EXPECTED_WEAKENED)) if a != b
    ]
    if diff_indices != [19, 20]:
        raise SystemExit(f"INVALID_CASE: unexpected weakened diff indices {diff_indices}")
    return baseline_bytes, weakened_bytes


def verify_sparkplug_pins(sparkplug):
    paths = list(PINS.keys())
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(sparkplug),
            "rev-parse",
            "HEAD",
            "HEAD^{tree}",
            *("HEAD:" + p for p in paths),
        ],
        text=True,
        timeout=10,
    ).splitlines()
    want_ids = [SPARKPLUG_HEAD, SPARKPLUG_TREE, *(PINS[p][0] for p in paths)]
    if out != want_ids:
        raise SystemExit("INVALID_CASE: Sparkplug git HEAD, tree, or blob pin mismatch")

    texts = {}
    for rel, (_, want_sha) in PINS.items():
        raw = (sparkplug / rel).read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != want_sha:
            raise SystemExit(f"INVALID_CASE: SHA-256 mismatch on {rel}: {got_sha} != {want_sha}")
        texts[rel] = raw.decode("utf-8")

    # Verify the adapter's source.sha256 list against the same checkout.
    adapter_manifest = ROOT / "adapters/sparkplug/source.sha256"
    for line in adapter_manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        want_sha, rel = line.split(None, 1)
        got_sha = hashlib.sha256((sparkplug / rel).read_bytes()).hexdigest()
        if got_sha != want_sha:
            raise SystemExit(f"INVALID_CASE: adapter pin mismatch on {rel}: {got_sha} != {want_sha}")

    return texts


def verify_test_and_ffi_contracts(texts):
    m2_l1 = texts["crates/sparkplug-cuda/tests/m2_l1.rs"]
    anchor = "#[test]\nfn malformed_calls_are_rejected() {\n"
    if m2_l1.count(anchor) != 1:
        raise SystemExit("INVALID_CASE: malformed_calls_are_rejected not uniquely located")
    start = m2_l1.index(anchor)
    end = m2_l1.index("\n}\n", start) + 3
    body = m2_l1[start:end]

    required_snippets = [
        "let c = Case::new(64, 64, 1, 8, 2.0, 22);",
        "let ok = place(&mut dev, &h, &c);",
        'assert!(matches!(dev.launch_m2(&M2Call::DraftHeadScreen(bad)), Err(BackendError::Invalid(_))), "{why}");',
        "let misaligned = SpkHeadArgs { x: ok.x + 2, ..ok };",
        "assert!(matches!(dev.launch_m2(&M2Call::DraftHeadScreen(misaligned)), Err(BackendError::Unsupported(_))));",
        "dev.sync().unwrap();",
    ]
    for snippet in required_snippets:
        if body.count(snippet) != 1:
            raise SystemExit(f"INVALID_CASE: missing unique m2_l1 snippet: {snippet}")
    if body.count("dev.launch_m2(&M2Call::DraftHeadScreen(ok)).unwrap();") != 2:
        raise SystemExit("INVALID_CASE: expected exactly two valid endpoint calls in m2_l1.rs")

    array_start = body.index("for (bad, why) in [\n") + len("for (bad, why) in [\n")
    array_end = body.index("\n    ] {", array_start)
    actual_lines = [line.strip() for line in body[array_start:array_end].splitlines()]
    if actual_lines != EXPECTED_RUST_MALFORMED_LINES:
        raise SystemExit("INVALID_CASE: m2_l1.rs malformed vector list drifted from frozen table")

    device_rs = texts["crates/sparkplug-cuda/src/device.rs"]
    for mapping in (
        "SPK_OK => Ok(()),",
        "SPK_E_UNSUPPORTED => Err(BackendError::Unsupported(what.into())),",
        "SPK_E_INVALID => Err(BackendError::Invalid(what.into())),",
    ):
        if device_rs.count(mapping) != 1:
            raise SystemExit(f"INVALID_CASE: unexpected device.rs status mapping: {mapping}")

    ffi_rs = texts["crates/sparkplug-cuda/src/step_graph/ffi.rs"]
    dispatch = "M2Call::DraftHeadScreen(a) => spk_m2_draft_head_screen(rt, a),"
    if ffi_rs.count(dispatch) != 1:
        raise SystemExit("INVALID_CASE: unexpected ffi.rs DraftHeadScreen dispatch")


def extract_validation_prefixes(texts):
    rescore = texts["crates/sparkplug-cuda/kernels/head_rescore.cuh"]
    krows_line = "constexpr uint32_t kRows = SPK_M2_SCREEN_ROWS;"
    if rescore.count(krows_line) != 1:
        raise SystemExit("INVALID_CASE: kRows definition not uniquely found in head_rescore.cuh")

    cu = texts["crates/sparkplug-cuda/kernels/l1_draft_screen.cu"]
    start_marker = "bool aligned(const void* ptr, uintptr_t a) { return ((uintptr_t)ptr & (a - 1u)) == 0u; }"
    end_marker = '    return spk_fail(rt, SPK_E_UNSUPPORTED, "L1: the head and Q2 codes must be 16-byte aligned, every other buffer 4-byte aligned");'
    if cu.count(start_marker) != 1 or cu.count(end_marker) != 1:
        raise SystemExit("INVALID_CASE: l1_draft_screen.cu validation prefix markers not unique")

    s_idx = cu.index(start_marker)
    e_idx = cu.index(end_marker, s_idx) + len(end_marker)
    after = cu[e_idx:]
    next_nonblank = next((line for line in after.splitlines() if line.strip()), "")
    if next_nonblank != "  ScreenP sp = {};":
        raise SystemExit(f"INVALID_CASE: expected compute boundary `  ScreenP sp = {{}};`, got {next_nonblank!r}")

    raw_prefix = cu[s_idx:e_idx]
    for forbidden in ("<<<", "spk_launch", "launch_screen", "launch_rescore", "k_q2_screen", "k_q2_select", "k_pick", "spk_launched"):
        if forbidden in raw_prefix:
            raise SystemExit(f"INVALID_CASE: compute/launch token {forbidden!r} inside validation prefix")

    marker_tail = (
        "\n  return l1_validation_compute_marker("
        "rt, a, v, d, rows, cap, tiles, groups32, groups64, "
        "stride, codes_bytes, params_bytes, entry_rows);\n}\n"
    )
    baseline_inc = f"namespace {{\n{krows_line}\n{raw_prefix}{marker_tail}"

    if raw_prefix.count(WEAKENED_GUARD_OLD) != 1:
        raise SystemExit(f"INVALID_CASE: weakened guard target {WEAKENED_GUARD_OLD!r} not unique")
    weakened_prefix = raw_prefix.replace(WEAKENED_GUARD_OLD, WEAKENED_GUARD_NEW, 1)
    weakened_inc = f"namespace {{\n{krows_line}\n{weakened_prefix}{marker_tail}"
    return baseline_inc, weakened_inc


def run_compile(cmd, label):
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        raise SystemExit(f"COMPILE_FAILED ({label}): exit {proc.returncode}")
    # Fail closed if our own probe emits any warning, or if the extracted prefix emits
    # anything other than upstream l1_draft_screen.cu:546's [-Wextra] ternary enum warning.
    upstream_ternary_warn = "enumerated and non-enumerated type in conditional expression [-Wextra]"
    for line in proc.stderr.splitlines():
        if "warning:" in line and (
            "probe.cpp" in line
            or ("l1_prefix_" in line and upstream_ternary_warn not in line)
        ):
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"UNEXPECTED_WARNING ({label}): {line}")
    return proc.stderr


def compare_capture(label, got_bytes, want_bytes, want_sha):
    got_sha = hashlib.sha256(got_bytes).hexdigest()
    if got_bytes == want_bytes and got_sha == want_sha:
        return None
    got_lines = got_bytes.decode("utf-8", errors="replace").splitlines()
    want_lines = want_bytes.decode("utf-8", errors="replace").splitlines()
    shared = min(len(got_lines), len(want_lines))
    for i in range(shared):
        if got_lines[i] != want_lines[i]:
            return (i, got_lines[i], want_lines[i])
    return (shared, f"<len {len(got_lines)}>", f"<len {len(want_lines)}>")


def run_probe(binary, fill):
    proc = subprocess.run([str(binary), str(fill)], capture_output=True, timeout=15)
    if proc.returncode != 0:
        sys.stderr.buffer.write(proc.stderr)
        raise SystemExit(f"PROBE_FAILED ({binary.name}, fill=0x{fill:02X}): exit {proc.returncode}")
    if proc.stderr:
        sys.stderr.buffer.write(proc.stderr)
        raise SystemExit(f"PROBE_UNEXPECTED_STDERR ({binary.name}, fill=0x{fill:02X})")
    return proc.stdout


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -IB tests/l1_validation/check.py SPARKPLUG_ROOT")
    sparkplug = Path(sys.argv[1]).resolve(strict=True)

    baseline_want, weakened_want = verify_frozen_oracle()
    texts = verify_sparkplug_pins(sparkplug)
    verify_test_and_ffi_contracts(texts)
    baseline_inc_text, weakened_inc_text = extract_validation_prefixes(texts)

    cuda = sparkplug / "crates/sparkplug-cuda"
    emu_inc = [f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}"]
    full_inc = [
        f"-I{ROOT / 'adapters/sparkplug'}",
        *emu_inc,
        f"-I{cuda / 'kernels'}",
        f"-I{cuda / 'shim'}",
        f"-I{cuda / 'include'}",
    ]

    with tempfile.TemporaryDirectory(prefix="l1-validation-") as d:
        tmp = Path(d)
        baseline_inc = tmp / "l1_prefix_baseline.inc"
        weakened_inc = tmp / "l1_prefix_weakened.inc"
        baseline_inc.write_text(baseline_inc_text, encoding="utf-8")
        weakened_inc.write_text(weakened_inc_text, encoding="utf-8")
        baseline_inc_sha = hashlib.sha256(baseline_inc.read_bytes()).hexdigest()
        weakened_inc_sha = hashlib.sha256(weakened_inc.read_bytes()).hexdigest()

        api_o = tmp / "api.o"
        emu_o = tmp / "cuda_emu.o"
        rt_o = tmp / "runtime.o"
        warn_bytes = 0
        warn_bytes += len(run_compile(["g++", *FLAGS, *emu_inc, "-c", str(ROOT / "emu/api.cpp"), "-o", str(api_o)], "api.cpp"))
        warn_bytes += len(run_compile(["g++", *FLAGS, *emu_inc, "-c", str(ROOT / "emu/cuda_emu.cpp"), "-o", str(emu_o)], "cuda_emu.cpp"))
        warn_bytes += len(run_compile(["g++", *FLAGS, *full_inc, "-c", str(ROOT / "adapters/sparkplug/runtime.cpp"), "-o", str(rt_o)], "runtime.cpp"))

        probe_baseline = tmp / "probe_baseline"
        probe_weakened = tmp / "probe_weakened"
        probe_cpp = str(ROOT / "tests/l1_validation/probe.cpp")
        warn_bytes += len(run_compile(
            ["g++", *FLAGS, *full_inc, f'-DL1_PREFIX_INC="{baseline_inc}"', probe_cpp, str(rt_o), str(api_o), str(emu_o), "-o", str(probe_baseline)],
            "probe_baseline",
        ))
        warn_bytes += len(run_compile(
            ["g++", *FLAGS, *full_inc, f'-DL1_PREFIX_INC="{weakened_inc}"', probe_cpp, str(rt_o), str(api_o), str(emu_o), "-o", str(probe_weakened)],
            "probe_weakened",
        ))

        print(f"prefix_baseline_sha256={baseline_inc_sha}")
        print(f"prefix_weakened_sha256={weakened_inc_sha}")
        print(f"compiler_header_stderr_bytes={warn_bytes}")

        # Green baseline verification across both fills.
        base_captures = {}
        for fill in FILLS:
            got = run_probe(probe_baseline, fill)
            diff = compare_capture(f"baseline_0x{fill:02X}", got, baseline_want, FROZEN_BASELINE_SHA256)
            if diff is not None:
                raise SystemExit(f"BASELINE_MISMATCH (fill=0x{fill:02X}) at index {diff[0]}: got={diff[1]} want={diff[2]}")
            base_captures[fill] = got
        if base_captures[FILLS[0]] != base_captures[FILLS[1]]:
            raise SystemExit("BASELINE_FILL_DIVERGENCE")

        rows = [json.loads(line) for line in base_captures[FILLS[0]].decode("utf-8").splitlines()]
        n_valid = sum(1 for r in rows if r["status"] == SPK_OK and r["marker_delta"] == 1)
        n_invalid = sum(1 for r in rows if r["status"] == SPK_E_INVALID and r["marker_delta"] == 0)
        n_unsup = sum(1 for r in rows if r["status"] == SPK_E_UNSUPPORTED and r["marker_delta"] == 0)
        total_launches = sum(r["launches_delta"] for r in rows)
        total_payload_writes = sum(r["payload_writes"] for r in rows)
        total_guard_writes = sum(r["guard_writes"] for r in rows)
        total_args_mut = sum(r["args_mutated"] for r in rows)
        print(
            f"baseline: GREEN MATCH (21/21 calls x 2 fills; valid={n_valid}, invalid={n_invalid}, "
            f"unsupported={n_unsup}, marker_total={rows[-1]['marker_total']}, launches={total_launches}, "
            f"payload_writes={total_payload_writes}, guard_writes={total_guard_writes}, "
            f"args_mutated={total_args_mut}, sha256={FROZEN_BASELINE_SHA256})"
        )

        # Red control verification (`drop_x_align_guard`) across both fills.
        weak_captures = {}
        for fill in FILLS:
            got = run_probe(probe_weakened, fill)
            base_diff = compare_capture(f"weakened_vs_baseline_0x{fill:02X}", got, baseline_want, FROZEN_BASELINE_SHA256)
            if base_diff is None or base_diff[0] != 19:
                raise SystemExit(f"WEAKENED_CONTROL_NOT_CAUGHT_AT_19 (fill=0x{fill:02X}): {base_diff}")
            pred_diff = compare_capture(f"weakened_vs_predicted_0x{fill:02X}", got, weakened_want, FROZEN_WEAKENED_SHA256)
            if pred_diff is not None:
                raise SystemExit(f"WEAKENED_PREDICTION_MISMATCH (fill=0x{fill:02X}) at index {pred_diff[0]}: got={pred_diff[1]} want={pred_diff[2]}")
            weak_captures[fill] = got
        if weak_captures[FILLS[0]] != weak_captures[FILLS[1]]:
            raise SystemExit("WEAKENED_FILL_DIVERGENCE")

        wrows = [json.loads(line) for line in weak_captures[FILLS[0]].decode("utf-8").splitlines()]
        print(
            f"weakened_control ({WEAKENED_GUARD_NAME}): RED CAUGHT AT PREDICTED INDEX 19 "
            f"(case={wrows[19]['case']}, status 2->0, marker_delta 0->1, marker_total 2->3, "
            f"invalid_still_rejected={sum(1 for r in wrows if r['status'] == SPK_E_INVALID)}, "
            f"sha256={FROZEN_WEAKENED_SHA256})"
        )
        print(
            "scope_note: host validation prefix only; skipped Rust CudaBackend/FFI, rt.cpp/CUDA sync, "
            "INT4/Q2 builders, and k_q2_screen/k_q2_select/k_rescore/k_pick compute kernels (0 GPU, 0 production credit)"
        )


if __name__ == "__main__":
    main()
