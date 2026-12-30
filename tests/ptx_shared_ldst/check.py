#!/usr/bin/env python3
"""Per-form differential GB10 parity + provenance + fail-closed + planted-fault checker for PTX-SHARED-LDST-01.

Verifies all 312 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 plain and
.volatile shared-memory scalar & vector (.v2/.v4) ld/st forms against the
frozen 2x-captured per-form GB10 golden binary (gpuq job 1067, 81,920 bytes =
32 threads x 160 dedicated non-aliased 16-byte raw output records, zero hash
folding), validates tests/ptx_shared_ldst/per_form_map.json, rejects all 48
>128-bit vector forms fail-closed, verifies 2 runtime alignment traps, 3 block
execution orders, and 6 planted negative controls (including cross-lane
.volatile handoff / ordering controls).
"""

import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import inline_ptx  # noqa: E402

GOLDEN_SHA256 = "7be8673bd353606b4b4c51180c75c50fae9cd3e3a4f525885f2ae4e385f79adc"
THREADS = 32
SLOTS_PER_THREAD = 160
REC_BYTES = 16
GOLDEN_BYTES = THREADS * SLOTS_PER_THREAD * REC_BYTES  # 81,920


def compile_and_link(compiler, lib, opt_level, src_path, workdir, tag):
    ii_raw = workdir / f"{tag}.raw.ii"
    ii_low = workdir / f"{tag}.low.ii"
    exe = workdir / f"{tag}.bin"
    pre = [
        compiler, "-E", "-P", "-x", "c++", "-std=c++20",
        "-DCUDA_EMULATOR_TRANSLATE_PTX",
        f"-O{opt_level}",
        f"-I{ROOT}",
        f"-I{ROOT / 'emu'}",
        f"-I{ROOT / 'emu' / 'include'}",
        "-include", str(ROOT / "emu" / "ptx_traps.h"),
        str(src_path), "-o", str(ii_raw),
    ]
    subprocess.run(pre, check=True)
    text = ii_raw.read_text(encoding="utf-8")
    low, report = inline_ptx.translate(text, strict=True)
    if tag == "clean":
        assert not report["refused"], f"unexpected refused ops: {report['refused']}"
        covered = set(report["lowered"]) & set(inline_ptx.SHARED_LDST)
        assert len(covered) == 312, f"expected all 312 SHARED_LDST forms executed, got {len(covered)}"
    ii_low.write_text(low, encoding="utf-8")
    bld = [
        compiler, "-x", "c++-cpp-output", "-std=c++20",
        f"-O{opt_level}",
        str(ii_low), "-x", "none", str(lib), "-pthread", "-o", str(exe),
    ]
    subprocess.run(bld, check=True)
    return exe


def check_invalid_forms():
    """All 48 ptxas-rejected >128-bit shared vector forms must fail closed."""
    invalid_specs = [
        (".v2", "b128", "{q0, q1}"),
        (".v4", "b64", "{l0, l1, l2, l3}"),
        (".v4", "u64", "{l0, l1, l2, l3}"),
        (".v4", "s64", "{l0, l1, l2, l3}"),
        (".v4", "f64", "{d0, d1, d2, d3}"),
        (".v4", "b128", "{q0, q1, q2, q3}"),
    ]
    rejected = 0
    for dirm in ("ld", "st"):
        for qual in ("", ".volatile"):
            for sp in ("shared", "shared::cta"):
                for vec, ty, regs in invalid_specs:
                    op = f"{dirm}{qual}.{sp}{vec}.{ty}"
                    if dirm == "ld":
                        body = f'"{op} {regs}, [%0];"'
                    else:
                        body = f'"{op} [%0], {regs};"'
                    snippet = f"""
void bad(unsigned a) {{
  {inline_ptx.MARKER} ("{{ .reg .b128 q0, q1, q2, q3; .reg .b64 l0, l1, l2, l3; .reg .f64 d0, d1, d2, d3; " {body} " }}" :: "r"(a) : "memory");
}}
"""
                    try:
                        inline_ptx.translate(snippet, strict=True)
                    except inline_ptx.Refuse as exc:
                        assert "translation marker" not in str(exc), f"marker error: {exc}"
                        rejected += 1
                    else:
                        raise AssertionError(f"invalid form unexpectedly accepted: {op}")
    assert rejected == 48, f"expected 48 invalid forms rejected, got {rejected}"


def verify_per_form_map():
    pmap = json.loads((HERE / "per_form_map.json").read_text(encoding="utf-8"))
    assert pmap["summary"]["ptxas_sm121a_accepted"] == 312
    assert pmap["summary"]["ptxas_sm121a_rejected"] == 48
    assert pmap["summary"]["translated_by_inline_ptx"] == 312
    assert pmap["summary"]["executed_in_gb10_kernel"] == 312
    assert pmap["summary"]["gb10_per_form_value_oracle"] == 312
    assert pmap["golden"]["sha256"] == GOLDEN_SHA256
    assert pmap["golden"]["bytes"] == GOLDEN_BYTES
    accepted_names = {row["form"] for row in pmap["accepted_forms"]}
    assert accepted_names == set(inline_ptx.SHARED_LDST), "per_form_map.json does not match inline_ptx.SHARED_LDST"
    return {row["slot_index"]: row["form"] for row in pmap["accepted_forms"] if row["form"].startswith("ld")}


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(THREADS):
        for s in range(SLOTS_PER_THREAD):
            off = (t * SLOTS_PER_THREAD + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                label = slot_to_form.get(s, f"handoff_slot_{s}")
                raise AssertionError(
                    f"GB10 per-form mismatch under order={order} at thread={t} slot={s} ({label}): "
                    f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
                )


def main():
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>", file=sys.stderr)
        return 2
    compiler, lib, opt_level = sys.argv[1], sys.argv[2], sys.argv[3]

    # 1. Verify exact 312-form table size & machine-readable provenance map
    assert len(inline_ptx.SHARED_LDST) == 312, f"expected 312 forms, got {len(inline_ptx.SHARED_LDST)}"
    slot_to_form = verify_per_form_map()

    # 2. Verify all 48 >128-bit vector forms fail closed at translation
    check_invalid_forms()

    # 3. Load frozen per-form GB10 golden (81,920 bytes)
    golden = (HERE / "gb10_golden.bin").read_bytes()
    assert len(golden) == GOLDEN_BYTES, f"golden size {len(golden)} != {GOLDEN_BYTES}"
    got_sha = hashlib.sha256(golden).hexdigest()
    assert got_sha == GOLDEN_SHA256, f"golden sha256 mismatch: {got_sha} != {GOLDEN_SHA256}"

    src_text = (HERE / "run.cu").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ptx_shared_ldst_") as td:
        workdir = pathlib.Path(td)
        exe = compile_and_link(compiler, lib, opt_level, HERE / "run.cu", workdir, "clean")

        # 4. Run under 3 block schedules and require bit-exact match on every per-form slot
        for order in ("forward", "reverse", "interleaved"):
            out_bin = workdir / f"emu_{order}.bin"
            env = os.environ.copy()
            env["CUDA_EMU_ORDER"] = order
            subprocess.run([str(exe), str(out_bin)], check=True, env=env)
            diff_per_form(out_bin.read_bytes(), golden, slot_to_form, order)

        # 5. Runtime fail-closed alignment traps
        for flag in ("--misaligned-v4", "--misaligned-b128"):
            proc = subprocess.run([str(exe), flag], capture_output=True, text=True)
            if proc.returncode >= 0:
                raise AssertionError(f"expected SIGABRT for {flag}, got rc={proc.returncode}")
            if -proc.returncode != signal.SIGABRT:
                raise AssertionError(f"expected SIGABRT for {flag}, got signal {-proc.returncode}")

        # 6. Six planted negative controls (value, lane-order, NaN, and cross-lane .volatile ordering)
        faults = [
            (
                "s8_sign_ext_to_u8",
                'asm volatile("ld" QUAL "." SPACE ".s8 %0, [%1];" : "=r"(r_s8) : "r"(a32) : "memory");',
                'asm volatile("ld" QUAL "." SPACE ".u8 %0, [%1];" : "=r"(r_s8) : "r"(a32) : "memory");',
            ),
            (
                "v2_b32_lane_swap",
                'asm volatile("ld" QUAL "." SPACE ".v2.b32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory");',
                'asm volatile("ld" QUAL "." SPACE ".v2.b32 {%1, %0}, [%2];" : "=r"(s0), "=r"(s1) : "r"(a32) : "memory");',
            ),
            (
                "v4_u32_elem_swap",
                'asm volatile("ld" QUAL "." SPACE ".v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory");',
                'asm volatile("ld" QUAL "." SPACE ".v4.u32 {%0, %2, %1, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(a32) : "memory");',
            ),
            (
                "f32_snan_payload",
                'const float f32_in = u2f(0x7f800001u | (static_cast<uint32_t>(TID) << 4));',
                'const float f32_in = u2f(0x7fc00001u | (static_cast<uint32_t>(TID) << 4));',
            ),
            (
                "volatile_shared_peer_to_self",
                'asm volatile("ld.volatile.shared.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");',
                'asm volatile("ld.volatile.shared.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(my_sh) : "memory");',
            ),
            (
                "volatile_cta_peer_to_self",
                'asm volatile("ld.volatile.shared::cta.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(peer_sh) : "memory");',
                'asm volatile("ld.volatile.shared::cta.v2.u64 {%0, %1}, [%2];" : "=l"(r0), "=l"(r1) : "r"(my_sh) : "memory");',
            ),
        ]
        for name, old, new in faults:
            count = src_text.count(old)
            assert count == 1, f"planted fault {name} matched {count} times"
            mut_src = workdir / f"fault_{name}.cu"
            mut_src.write_text(src_text.replace(old, new, 1), encoding="utf-8")
            mut_exe = compile_and_link(compiler, lib, "1", mut_src, workdir, f"fault_{name}")
            mut_out = workdir / f"fault_{name}.out"
            subprocess.run([str(mut_exe), str(mut_out)], check=True)
            if mut_out.read_bytes() == golden:
                raise AssertionError(f"planted fault {name} was NOT detected!")

    print(
        f"PASS: 312/312 sm_121a shared ld/st forms verified per-form vs GB10 "
        f"(81,920 B non-aliased, sha256={GOLDEN_SHA256}, 3 orders, 48/48 invalid rejected, 2/2 traps, 6/6 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
