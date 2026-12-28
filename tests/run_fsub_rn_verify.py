#!/usr/bin/env python3
"""Portable CPU verification runner and exact rational (`fractions.Fraction`)
cross-check for standalone `emu/fsub_rn.h` (`__fsub_rn` / `sub.rn.f32`).

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

CANONICAL_NAN = 0x7FFF_FFFF

FMA_PROBE_SRC = """\
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__attribute__((noinline)) float fma_probe(float v, float c) { return v * v - c; }

int main() {
  volatile float vv = 1.0f + 0x1p-12f;
  volatile float vc = 1.0f + 0x1p-11f;
  float r = fma_probe(vv, vc);
  uint32_t u = 0;
  memcpy(&u, &r, sizeof u);
  printf("%08x\\n", u);
  return 0;
}
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def decode_f32_exact(u: int) -> tuple[str, int, Fraction]:
    """Decode IEEE-754 binary32 word into ('nan'|'inf'|'zero'|'finite', sign_bit, exact_rational)."""
    sign = (u >> 31) & 1
    exp = (u >> 23) & 0xFF
    mant = u & 0x7F_FFFF
    if exp == 0xFF:
        return ("nan" if mant else "inf", sign, Fraction(0))
    if exp == 0:
        if mant == 0:
            return ("zero", sign, Fraction(0))
        val = Fraction(mant, 1 << 149)
        return ("finite", sign, -val if sign else val)
    sig = (1 << 23) | mant
    if exp - 150 >= 0:
        val = Fraction(sig << (exp - 150), 1)
    else:
        val = Fraction(sig, 1 << (150 - exp))
    return ("finite", sign, -val if sign else val)


def encode_f32_rne_exact(val: Fraction) -> int:
    """Round exact rational `val` to IEEE-754 binary32 under round-to-nearest-even (gradual underflow)."""
    if val == 0:
        return 0x0000_0000
    sign = 1 if val < 0 else 0
    mag = -val if sign else val

    overflow_tie = Fraction((1 << 25) - 1, 1) * (1 << 103)
    if mag >= overflow_tie:
        return (sign << 31) | 0x7F80_0000

    sub_limit = Fraction(1, 1 << 126)
    if mag < sub_limit:
        scaled = mag * (1 << 149)
        q, r = divmod(scaled.numerator, scaled.denominator)
        twice_r = 2 * r
        if twice_r > scaled.denominator or (twice_r == scaled.denominator and (q & 1) == 1):
            q += 1
        if q == 0:
            return sign << 31
        if q >= (1 << 23):
            return (sign << 31) | 0x0080_0000
        return (sign << 31) | q

    num, den = mag.numerator, mag.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    shift = 23 - e
    scaled = mag * (1 << shift) if shift >= 0 else mag / (1 << (-shift))
    q, r = divmod(scaled.numerator, scaled.denominator)
    twice_r = 2 * r
    if twice_r > scaled.denominator or (twice_r == scaled.denominator and (q & 1) == 1):
        q += 1
    if q >= (1 << 24):
        q >>= 1
        e += 1
    if e > 127:
        return (sign << 31) | 0x7F80_0000
    biased = e + 127
    return (sign << 31) | (biased << 23) | (q & 0x7F_FFFF)


def exact_rational_fsub_rn(ua: int, ub: int) -> int:
    ka, sa, va = decode_f32_exact(ua)
    kb, sb, vb = decode_f32_exact(ub)
    if ka == "nan" or kb == "nan":
        return CANONICAL_NAN
    if ka == "inf" and kb == "inf":
        if sa == sb:
            return CANONICAL_NAN
        return (sa << 31) | 0x7F80_0000
    if ka == "inf":
        return (sa << 31) | 0x7F80_0000
    if kb == "inf":
        return ((sb ^ 1) << 31) | 0x7F80_0000
    if ka == "zero" and kb == "zero":
        return 0x8000_0000 if (sa == 1 and sb == 0) else 0x0000_0000
    diff = va - vb
    if diff == 0:
        return 0x0000_0000
    return encode_f32_rne_exact(diff)


def x86_host_supports_fma(arch: str) -> bool:
    if arch not in ("x86_64", "AMD64", "i686", "i386"):
        return False
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return False
    for line in cpuinfo.read_text(errors="replace").splitlines():
        if line.lower().startswith("flags"):
            _, _, rhs = line.partition(":")
            if "fma" in rhs.split():
                return True
    return False


def detect_fma_contraction(
    cxx_cmd: list[str],
    extra_cxxflags: list[str],
    arch: str,
    tdir: Path,
    env: dict[str, str],
) -> tuple[bool, list[str], str]:
    """Return (target_has_fma, fast_extra_flags, probe_bits); pass -mfma on x86 only when compiler+host support it."""
    probe_cpp = tdir / "probe_fma.cpp"
    probe_cpp.write_text(FMA_PROBE_SRC)

    candidates: list[list[str]] = [[]]
    if (
        x86_host_supports_fma(arch)
        and "-mfma" not in extra_cxxflags
        and "-mno-fma" not in extra_cxxflags
    ):
        candidates = [["-mfma"], []]

    for idx, cand in enumerate(candidates):
        probe_bin = tdir / f"probe_fma_{idx}"
        comp = subprocess.run(
            [
                *cxx_cmd,
                "-std=c++17", "-O3", "-Wall", "-Wextra",
                "-ffp-contract=fast",
                *cand,
                *extra_cxxflags,
                str(probe_cpp),
                "-o", str(probe_bin),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0 or comp.stderr.strip() != "":
            if cand:
                continue
            raise SystemExit(f"FMA probe compilation failed: {comp.stderr.strip()}")
        run = subprocess.run([str(probe_bin)], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            if cand:
                continue
            raise SystemExit(f"FMA probe failed (exit {run.returncode}): {run.stderr.strip()}")
        bits = run.stdout.strip()
        if bits == "33800000":
            return (True, cand, bits)
        if bits != "00000000":
            raise SystemExit(f"Unexpected FMA probe result: {bits!r}")
        if not cand:
            return (False, cand, bits)
    raise SystemExit("No usable FMA probe")


def read_git_provenance(root: Path) -> dict | None:
    if not (root / ".git").exists():
        return None
    try:
        branch = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        tree = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD^{tree}"], text=True).strip()
        commit_iso = subprocess.check_output(["git", "-C", str(root), "log", "-1", "--format=%cI"], text=True).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"], text=True
        ).strip()
        return {
            "branch": branch,
            "head": head,
            "tree": tree,
            "commit_iso": commit_iso,
            "worktree_clean": porcelain == "",
        }
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    if not __debug__:
        raise SystemExit("Verification requires Python assertions. Run without -O.")
    if len(sys.argv) != 2:
        sys.stderr.write("usage: run_fsub_rn_verify.py <artifact_out_dir>\n")
        return 2

    standalone_root = Path(__file__).resolve().parents[1]
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        log_lines.append(msg)

    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log(f"started_utc={started_utc}")

    cxx_cmd = shlex.split(os.environ.get("CXX", "g++"))
    extra_cxxflags = shlex.split(os.environ.get("CXXFLAGS", ""))
    gxx_ver = subprocess.check_output([*cxx_cmd, "--version"], text=True).splitlines()[0]
    arch = platform.machine()
    git_prov = read_git_provenance(standalone_root)
    if git_prov is not None:
        log(
            f"git_provenance: branch={git_prov['branch']} head={git_prov['head']} "
            f"tree={git_prov['tree']} commit_iso={git_prov['commit_iso']} "
            f"clean={git_prov['worktree_clean']}"
        )
    log(f"toolchain={gxx_ver} arch={arch}")

    # Independent pure-Python exact rational (`fractions.Fraction`) check over 78 x 78 = 6,084 boundary pairs
    critical_words = [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00000002, 0x80000002,
        0x00000003, 0x80000003, 0x003FFFFF, 0x803FFFFF, 0x00400000, 0x80400000,
        0x007FFFFE, 0x807FFFFE, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
        0x00800001, 0x80800001, 0x00FFFFFF, 0x80FFFFFF, 0x01000000, 0x81000000,
        0x33000000, 0xB3000000, 0x337FFFFF, 0xB37FFFFF, 0x33800000, 0xB3800000,
        0x33BFFFFF, 0xB3BFFFFF, 0x33C00000, 0xB3C00000, 0x34000000, 0xB4000000,
        0x34400000, 0xB4400000, 0x3EFFFFFF, 0xBEFFFFFF, 0x3F000000, 0xBF000000,
        0x3F7FFFFE, 0xBF7FFFFE, 0x3F7FFFFF, 0xBF7FFFFF, 0x3F800000, 0xBF800000,
        0x3F800001, 0xBF800001, 0x3F800002, 0xBF800002, 0x3F801000, 0x3F802000,
        0x4053FFFF, 0x40540000, 0x72FFFFFF, 0xF2FFFFFF, 0x73000000, 0xF3000000,
        0x73000001, 0xF3000001, 0x7F7FFFFE, 0xFF7FFFFE, 0x7F7FFFFF, 0xFF7FFFFF,
        0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001, 0x7FBFFFFF, 0xFFBFFFFF,
        0x7FC00000, 0xFFC00000, 0x7FC01234, 0xFFC01234, 0x7FFFFFFF, 0xFFFFFFFF,
    ]
    assert len(critical_words) == 78

    assert exact_rational_fsub_rn(0x80000000, 0x00000000) == 0x80000000
    assert exact_rational_fsub_rn(0x00000000, 0x00000000) == 0x00000000
    assert exact_rational_fsub_rn(0x80000000, 0x80000000) == 0x00000000
    assert exact_rational_fsub_rn(0x3F800000, 0x33BFFFFF) == 0x3F7FFFFF
    assert exact_rational_fsub_rn(0x3F800000, 0x33C00000) == 0x3F7FFFFE
    assert exact_rational_fsub_rn(0x7F7FFFFF, 0xF3000000) == 0x7F800000
    assert exact_rational_fsub_rn(0x7F7FFFFF, 0xF2FFFFFF) == 0x7F7FFFFF

    rational_table = bytearray()
    for ua in critical_words:
        for ub in critical_words:
            want = exact_rational_fsub_rn(ua, ub)
            rational_table.extend(ua.to_bytes(4, "little"))
            rational_table.extend(ub.to_bytes(4, "little"))
            rational_table.extend(want.to_bytes(4, "little"))
    (out_dir / "rational_oracle_6084.bin").write_bytes(bytes(rational_table))
    log(f"python_exact_rational_oracle_6084_sha256={sha256_bytes(bytes(rational_table))}")

    env_clean = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C"}

    with tempfile.TemporaryDirectory(prefix="fsub-rn-verify-build-") as tmp:
        tdir = Path(tmp)

        fma_capable, fma_flags, probe_bits = detect_fma_contraction(
            cxx_cmd, extra_cxxflags, arch, tdir, env_clean
        )
        fast_mode = "fast_contract" if fma_capable else "fast_contract_no_target_fma"
        log(
            f"fma_capability: target_has_fma={fma_capable} fast_extra_flags={fma_flags} "
            f"probe_bits={probe_bits} fast_mode={fast_mode}"
        )

        bin_std = tdir / "fsub_rn_oracle_standard"
        cmd_std = [
            *cxx_cmd,
            "-std=c++17", "-O2", "-Wall", "-Wextra",
            "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
            *extra_cxxflags,
            "-ffp-contract=off",
            f"-I{standalone_root / 'emu'}",
            f"-I{standalone_root / 'emu/include'}",
            str(standalone_root / "emu/cuda_emu.cpp"),
            str(standalone_root / "tests/fsub_rn_oracle.cpp"),
            "-o", str(bin_std),
        ]
        t0 = time.monotonic()
        c1 = subprocess.run(cmd_std, env=env_clean, capture_output=True, text=True, check=True)
        c1_s = round(time.monotonic() - t0, 4)
        assert c1.stderr.strip() == "", f"unexpected compiler warnings in standard build:\n{c1.stderr}"

        bin_fast = tdir / "fsub_rn_oracle_fast_contract"
        cmd_fast = [
            *cxx_cmd,
            "-std=c++17", "-O3", "-Wall", "-Wextra",
            "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
            "-ffp-contract=fast",
            *fma_flags,
            *extra_cxxflags,
            f"-I{standalone_root / 'emu'}",
            f"-I{standalone_root / 'emu/include'}",
            str(standalone_root / "emu/cuda_emu.cpp"),
            str(standalone_root / "tests/fsub_rn_oracle.cpp"),
            "-o", str(bin_fast),
        ]
        t0 = time.monotonic()
        c2 = subprocess.run(cmd_fast, env=env_clean, capture_output=True, text=True, check=True)
        c2_s = round(time.monotonic() - t0, 4)
        assert c2.stderr.strip() == "", f"unexpected compiler warnings in fast_contract build:\n{c2.stderr}"

        rat_cpp = tdir / "check_rational_table.cpp"
        rat_cpp.write_text(
            '#include "fsub_rn.h"\n'
            "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n"
            "int main(int argc, char** argv) {\n"
            "  if (argc < 2) return 2;\n"
            "  FILE* fp = std::fopen(argv[1], \"rb\");\n"
            "  if (!fp) return 2;\n"
            "  uint32_t rec[3]; size_t n = 0;\n"
            "  while (std::fread(rec, 4, 3, fp) == 3) {\n"
            "    uint32_t got = emu::bits<uint32_t>(__fsub_rn(emu::bits<float>(rec[0]), emu::bits<float>(rec[1])));\n"
            "    if (got != rec[2]) { std::fprintf(stderr, \"mismatch %zu: %08x - %08x got %08x want %08x\\n\", n, rec[0], rec[1], got, rec[2]); return 1; }\n"
            "    n++;\n"
            "  }\n"
            "  std::fclose(fp);\n"
            "  std::printf(\"RATIONAL_TABLE_PASS %zu\\n\", n);\n"
            "  return 0;\n"
            "}\n"
        )
        bin_rat = tdir / "check_rational_table"
        c3 = subprocess.run(
            [
                *cxx_cmd, "-std=c++17", "-O2", "-Wall", "-Wextra",
                *extra_cxxflags,
                f"-I{standalone_root / 'emu'}", str(rat_cpp), "-o", str(bin_rat),
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=True,
        )
        assert c3.stderr.strip() == "", f"unexpected compiler warnings in rational-table build:\n{c3.stderr}"

        bin_std_sha = sha256_file(bin_std)
        bin_fast_sha = sha256_file(bin_fast)

        t0 = time.monotonic()
        r1 = subprocess.run(
            [str(bin_std), "standard", str(out_dir / "obs_standard.json")],
            env=env_clean, capture_output=True, text=True, check=True,
        )
        r1_s = round(time.monotonic() - t0, 4)

        t0 = time.monotonic()
        r2 = subprocess.run(
            [str(bin_fast), fast_mode, str(out_dir / "obs_fast_contract.json")],
            env=env_clean, capture_output=True, text=True, check=True,
        )
        r2_s = round(time.monotonic() - t0, 4)

        r3 = subprocess.run(
            [str(bin_rat), str(out_dir / "rational_oracle_6084.bin")],
            env=env_clean, capture_output=True, text=True, check=True,
        )

    log(f"standard_run ({r1_s}s): {r1.stdout.strip()}")
    log(f"{fast_mode}_run ({r2_s}s): {r2.stdout.strip()}")
    if r3.stdout.strip() != "RATIONAL_TABLE_PASS 6084":
        raise SystemExit(f"Incomplete rational cross-check: {r3.stdout.strip()}")
    log(f"rational_crosscheck: {r3.stdout.strip()}")

    obs_std = json.loads((out_dir / "obs_standard.json").read_text())
    obs_fast = json.loads((out_dir / "obs_fast_contract.json").read_text())
    # Uncontracted subtraction assertion is unconditional across all builds and targets
    assert obs_std["uncontracted_fsub_bits"] == "00000000"
    assert obs_fast["uncontracted_fsub_bits"] == "00000000"
    assert obs_std["mutant_f4_inline_bits"] == "00000000"
    assert obs_std["f4_status"] == "not-applicable-contract-off"
    if fma_capable:
        assert obs_fast["mutant_f4_inline_bits"] == "33800000"
        assert obs_fast["f4_status"] == "caught-target-FMA"
        f4_status = "caught-target-FMA"
        falsifiers_caught = 6
        falsifiers_skipped = 0
        log(
            "contraction_barrier_verified=PASS "
            f"(standard: 00000000; fast_contract: __fsub_rn=00000000 vs single_expr_f4=33800000, "
            f"f4_status={f4_status}, fast_extra_flags={fma_flags})"
        )
    else:
        assert obs_fast["mutant_f4_inline_bits"] == "00000000"
        assert obs_fast["f4_status"] == "skipped-no-target-FMA"
        f4_status = "skipped-no-target-FMA"
        falsifiers_caught = 5
        falsifiers_skipped = 1
        log(
            "contraction_barrier_verified=PASS_F4_SKIPPED "
            "(standard: 00000000; fast_contract_no_target_fma: __fsub_rn=00000000, "
            "single_expr_f4=00000000, f4_status=skipped-no-target-FMA)"
        )

    ended_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log(f"ended_utc={ended_utc}")
    log("ALL_FSUB_RN_GATES_PASS")

    log_path = out_dir / "run.log"
    log_path.write_text("\n".join(log_lines) + "\n")

    summary = {
        "schema": "cuda-emulator.fsub-rn-standalone-verification.v3",
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "git_provenance": git_prov,
        "toolchain": gxx_ver,
        "arch": arch,
        "compiler_warnings": 0,
        "fma_capability": {
            "arch": arch,
            "target_has_fma": fma_capable,
            "fast_extra_flags": fma_flags,
            "fast_mode": fast_mode,
            "f4_control_status": f4_status,
            "probe_bits": probe_bits,
        },
        "binaries_sha256": {
            "standard_ffp_contract_off": bin_std_sha,
            "fast_contract_O3": bin_fast_sha,
        },
        "timings_sec": {
            "compile_standard": c1_s,
            "compile_fast_contract": c2_s,
            "run_standard": r1_s,
            "run_fast_contract": r2_s,
        },
        "counts": {
            "exact_named_vectors": obs_std["exact_named_vectors_passed"],
            "cartesian_fp64_pairs": obs_std["cartesian_pairs_passed"],
            "exact_rational_python_pairs": 6084,
            "dynamic_fesetround_modes": 3,
            "fiber_lanes": 64,
            "red_falsifiers_caught": falsifiers_caught,
            "red_falsifiers_skipped_no_target_fma": falsifiers_skipped,
        },
        "obs_standard": obs_std,
        "obs_fast_contract": obs_fast,
        "rational_table_sha256": sha256_file(out_dir / "rational_oracle_6084.bin"),
        "log_sha256": sha256_file(log_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr or error.stdout or str(error)) from error
