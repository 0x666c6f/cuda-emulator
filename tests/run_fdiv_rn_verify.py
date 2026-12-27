#!/usr/bin/env python3
"""Portable CPU verification runner and exact rational (`fractions.Fraction`)
cross-check for standalone `emu/fdiv_rn.h` (`__fdiv_rn`, `emu::div_rn`, and `emu_div`).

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

RECIP_PROBE_SRC = """\
#include <stdint.h>
#include <stdio.h>
#include <string.h>

__attribute__((noinline)) float recip_probe(float v, float d) { return v / d; }

int main() {
  volatile float vv = 5.0f;
  volatile float vd = 3.0f;
  float r = recip_probe(vv, vd);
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


def encode_f32_rne_exact(val: Fraction, zero_sign: int = 0) -> int:
    if val == 0:
        return (zero_sign << 31)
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


def exact_rational_fdiv_rn(ua: int, ub: int) -> int:
    ka, sa, va = decode_f32_exact(ua)
    kb, sb, vb = decode_f32_exact(ub)
    sign = sa ^ sb
    if ka == "nan" or kb == "nan":
        return CANONICAL_NAN
    if (ka == "zero" and kb == "zero") or (ka == "inf" and kb == "inf"):
        return CANONICAL_NAN
    if kb == "zero" or ka == "inf":
        return (sign << 31) | 0x7F80_0000
    if ka == "zero" or kb == "inf":
        return sign << 31
    return encode_f32_rne_exact(va / vb, zero_sign=sign)


def detect_recip_rewrite(
    cxx_cmd: list[str],
    extra_cxxflags: list[str],
    tdir: Path,
    env: dict[str, str],
) -> tuple[bool, list[str], str]:
    """Probe whether `-freciprocal-math` rewrites `5.0f / 3.0f` to `0x3fd55556` under active CXX/CXXFLAGS."""
    probe_cpp = tdir / "probe_recip.cpp"
    probe_cpp.write_text(RECIP_PROBE_SRC)

    candidates: list[list[str]] = [[]]
    if "-fno-reciprocal-math" not in extra_cxxflags and "-freciprocal-math" not in extra_cxxflags:
        candidates = [["-freciprocal-math"], []]

    for idx, cand in enumerate(candidates):
        probe_bin = tdir / f"probe_recip_{idx}"
        comp = subprocess.run(
            [
                *cxx_cmd,
                "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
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
            raise SystemExit(f"Reciprocal probe compilation failed: {comp.stderr.strip()}")
        run = subprocess.run([str(probe_bin)], env=env, capture_output=True, text=True)
        if run.returncode != 0:
            if cand:
                continue
            raise SystemExit(f"Reciprocal probe failed (exit {run.returncode}): {run.stderr.strip()}")
        bits = run.stdout.strip()
        if bits == "3fd55556":
            return (True, cand, bits)
        if bits != "3fd55555":
            raise SystemExit(f"Unexpected reciprocal probe result: {bits!r}")
        if not cand:
            return (False, cand, bits)
    return (False, [], "3fd55555")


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
        sys.stderr.write("usage: run_fdiv_rn_verify.py <artifact_out_dir>\n")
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

    critical_words = [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00000002, 0x80000002,
        0x00000003, 0x80000003, 0x00000005, 0x80000005, 0x003FFFFF, 0x803FFFFF,
        0x00400000, 0x80400000, 0x007FFFFE, 0x807FFFFE, 0x007FFFFF, 0x807FFFFF,
        0x00800000, 0x80800000, 0x00800001, 0x80800001, 0x00FFFFFF, 0x80FFFFFF,
        0x01000000, 0x81000000, 0x33800000, 0xB3800000, 0x3EAAAAAB, 0xBEAAAAAB,
        0x3F000000, 0xBF000000, 0x3F7FFFFE, 0xBF7FFFFE, 0x3F7FFFFF, 0xBF7FFFFF,
        0x3F800000, 0xBF800000, 0x3F800001, 0xBF800001, 0x3F800002, 0xBF800002,
        0x3FC00000, 0xBFC00000, 0x3FC00004, 0xBFC00004, 0x3FD55555, 0xBFD55555,
        0x3FFFFFFF, 0xBFFFFFFF, 0x40000000, 0xC0000000, 0x40000001, 0xC0000001,
        0x40400000, 0xC0400000, 0x40800000, 0xC0800000, 0x40A00000, 0xC0A00000,
        0x40E00000, 0xC0E00000, 0x7E7FFFFF, 0xFE7FFFFF, 0x7F7FFFFE, 0xFF7FFFFE,
        0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7F800001, 0xFF800001,
        0x7FBFFFFF, 0xFFBFFFFF, 0x7FC12345, 0xFFC12345, 0x7FFFFFFF, 0xFFFFFFFF,
    ]
    assert len(critical_words) == 78

    assert exact_rational_fdiv_rn(0x40A00000, 0x40400000) == 0x3FD55555
    assert exact_rational_fdiv_rn(0x00FFFFFF, 0x40000000) == 0x00800000
    assert exact_rational_fdiv_rn(0x3FC00004, 0x3FC00000) == 0x3F800003
    assert exact_rational_fdiv_rn(0x80000001, 0x40000000) == 0x80000000
    assert exact_rational_fdiv_rn(0x80000000, 0x00000000) == CANONICAL_NAN

    rational_table = bytearray()
    for ua in critical_words:
        for ub in critical_words:
            want = exact_rational_fdiv_rn(ua, ub)
            rational_table.extend(ua.to_bytes(4, "little"))
            rational_table.extend(ub.to_bytes(4, "little"))
            rational_table.extend(want.to_bytes(4, "little"))
    (out_dir / "rational_oracle_6084.bin").write_bytes(bytes(rational_table))
    log(f"python_exact_rational_oracle_6084_sha256={sha256_bytes(bytes(rational_table))}")

    env_clean = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C"}

    with tempfile.TemporaryDirectory(prefix="fdiv-rn-verify-build-") as tmp:
        tdir = Path(tmp)

        recip_capable, recip_flags, probe_bits = detect_recip_rewrite(
            cxx_cmd, extra_cxxflags, tdir, env_clean
        )
        fast_mode = "fast_recip" if recip_capable else "fast_no_target_recip"
        log(
            f"recip_capability: target_has_recip={recip_capable} fast_extra_flags={recip_flags} "
            f"probe_bits={probe_bits} fast_mode={fast_mode}"
        )

        bin_std = tdir / "fdiv_rn_oracle_standard"
        cmd_std = [
            *cxx_cmd,
            "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
            *extra_cxxflags,
            "-ffp-contract=off", "-fno-reciprocal-math",
            f"-I{standalone_root / 'emu'}",
            f"-I{standalone_root / 'emu/include'}",
            str(standalone_root / "emu/api.cpp"),
            str(standalone_root / "emu/cuda_emu.cpp"),
            str(standalone_root / "tests/fdiv_rn_oracle.cpp"),
            "-o", str(bin_std),
        ]
        t0 = time.monotonic()
        c1 = subprocess.run(cmd_std, env=env_clean, capture_output=True, text=True, check=True)
        c1_s = round(time.monotonic() - t0, 4)
        assert c1.stderr.strip() == "", f"unexpected compiler stderr in standard build:\n{c1.stderr}"

        bin_fast = tdir / "fdiv_rn_oracle_fast"
        cmd_fast = [
            *cxx_cmd,
            "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
            "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
            "-ffp-contract=fast",
            *recip_flags,
            *extra_cxxflags,
            f"-I{standalone_root / 'emu'}",
            f"-I{standalone_root / 'emu/include'}",
            str(standalone_root / "emu/api.cpp"),
            str(standalone_root / "emu/cuda_emu.cpp"),
            str(standalone_root / "tests/fdiv_rn_oracle.cpp"),
            "-o", str(bin_fast),
        ]
        t0 = time.monotonic()
        c2 = subprocess.run(cmd_fast, env=env_clean, capture_output=True, text=True, check=True)
        c2_s = round(time.monotonic() - t0, 4)
        assert c2.stderr.strip() == "", f"unexpected compiler stderr in fast build:\n{c2.stderr}"

        rat_cpp = tdir / "check_rational_table.cpp"
        rat_cpp.write_text(
            '#include "cuda_emu.h"\n'
            "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n"
            'extern "C" uint32_t emu_div(uint32_t, uint32_t);\n'
            "int main(int argc, char** argv) {\n"
            "  if (argc < 2) return 2;\n"
            "  FILE* fp = std::fopen(argv[1], \"rb\");\n"
            "  if (!fp) return 2;\n"
            "  uint32_t rec[3]; size_t n = 0;\n"
            "  while (std::fread(rec, 4, 3, fp) == 3) {\n"
            "    uint32_t got_inl = emu::bits<uint32_t>(__fdiv_rn(emu::bits<float>(rec[0]), emu::bits<float>(rec[1])));\n"
            "    uint32_t got_abi = emu_div(rec[0], rec[1]);\n"
            "    if (got_inl != rec[2] || got_abi != rec[2]) {\n"
            "      std::fprintf(stderr, \"mismatch %zu: %08x / %08x inl=%08x abi=%08x want=%08x\\n\", n, rec[0], rec[1], got_inl, got_abi, rec[2]);\n"
            "      return 1;\n"
            "    }\n"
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
                *cxx_cmd, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
                "-ffp-contract=off",
                *extra_cxxflags,
                f"-I{standalone_root / 'emu'}",
                f"-I{standalone_root / 'emu/include'}",
                str(standalone_root / "emu/cuda_emu.cpp"),
                str(rat_cpp),
                "-o", str(bin_rat),
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=True,
        )
        assert c3.stderr.strip() == "", f"unexpected compiler stderr in rational-table build:\n{c3.stderr}"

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
            [str(bin_fast), fast_mode, str(out_dir / "obs_fast.json")],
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
    obs_fast = json.loads((out_dir / "obs_fast.json").read_text())
    assert obs_std["unrewritten_fdiv_bits"] == "3fd55555"
    assert obs_fast["unrewritten_fdiv_bits"] == "3fd55555"
    assert obs_std["mutant_f4_plain_div_bits"] == "3fd55555"
    assert obs_std["f4_status"] == "not-applicable-standard"
    if recip_capable:
        assert obs_fast["mutant_f4_plain_div_bits"] == "3fd55556"
        assert obs_fast["f4_status"] == "caught-target-recip"
        f4_status = "caught-target-recip"
        falsifiers_caught = 6
        falsifiers_skipped = 0
        log(
            "reciprocal_barrier_verified=PASS "
            f"(standard: 3fd55555; fast_recip: __fdiv_rn=3fd55555 vs plain_div_f4=3fd55556, "
            f"f4_status={f4_status}, fast_extra_flags={recip_flags})"
        )
    else:
        assert obs_fast["mutant_f4_plain_div_bits"] == "3fd55555"
        assert obs_fast["f4_status"] == "skipped-no-target-recip"
        f4_status = "skipped-no-target-recip"
        falsifiers_caught = 5
        falsifiers_skipped = 1
        log(
            "reciprocal_barrier_verified=PASS_F4_SKIPPED "
            "(standard: 3fd55555; fast_no_target_recip: __fdiv_rn=3fd55555, "
            "plain_div_f4=3fd55555, f4_status=skipped-no-target-recip)"
        )

    ended_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log(f"ended_utc={ended_utc}")
    log("ALL_FDIV_RN_GATES_PASS")

    log_path = out_dir / "run.log"
    log_path.write_text("\n".join(log_lines) + "\n")

    summary = {
        "schema": "sparkplug.fdiv-rn-standalone-verification.v1",
        "started_utc": started_utc,
        "ended_utc": ended_utc,
        "git_provenance": git_prov,
        "toolchain": gxx_ver,
        "arch": arch,
        "compiler_warnings": 0,
        "recip_capability": {
            "arch": arch,
            "target_has_recip": recip_capable,
            "fast_extra_flags": recip_flags,
            "fast_mode": fast_mode,
            "f4_control_status": f4_status,
            "probe_bits": probe_bits,
        },
        "binaries_sha256": {
            "standard_ffp_contract_off": bin_std_sha,
            "fast_O3": bin_fast_sha,
        },
        "timings_sec": {
            "compile_standard": c1_s,
            "compile_fast": c2_s,
            "run_standard": r1_s,
            "run_fast": r2_s,
        },
        "counts": {
            "hosttest_division_exponent_pairs": obs_std["hosttest_division_exponent_pairs_passed"],
            "exact_named_vectors": obs_std["exact_named_vectors_passed"],
            "cartesian_fp64_pairs": obs_std["cartesian_pairs_passed"],
            "exact_rational_python_pairs": 6084,
            "dynamic_fesetround_modes": 3,
            "fiber_lanes": 64,
            "red_falsifiers_caught": falsifiers_caught,
            "red_falsifiers_skipped_no_target_recip": falsifiers_skipped,
        },
        "obs_standard": obs_std,
        "obs_fast": obs_fast,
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
