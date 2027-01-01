#!/usr/bin/env python3
"""Day-1 per-form GB10 parity + provenance + fail-closed + planted-fault checker for PTX-LOCAL-LDST-01.

Verifies all 156 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 plain and
.volatile local-memory scalar, .v2, .v4, and .b128 ld/st forms + per-lane stack
isolation across __syncthreads() against the frozen 2x-captured per-form GB10
golden (40,960 B = 32 threads x 80 non-aliased 16-byte Rec128 slots, zero hash
folding), validates per_form_map.json, rejects all 24 >128-bit vector forms
fail-closed, verifies 3 runtime traps (non-local, misaligned v4, misaligned b128),
3 block execution orders, and 5 planted negative controls.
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

THREADS = 32
SLOTS_PER_THREAD = 80
REC_BYTES = 16
GOLDEN_BYTES = THREADS * SLOTS_PER_THREAD * REC_BYTES  # 40,960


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
        covered = set(report["lowered"]) & set(inline_ptx.LOCAL_LDST)
        assert len(covered) == 156, f"expected all 156 LOCAL_LDST forms executed, got {len(covered)}"
    ii_low.write_text(low, encoding="utf-8")
    bld = [
        compiler, "-x", "c++-cpp-output", "-std=c++20",
        f"-O{opt_level}",
        str(ii_low), "-x", "none", str(lib), "-pthread", "-o", str(exe),
    ]
    subprocess.run(bld, check=True)
    return exe


def check_rejected_24():
    """All 24 ptxas-rejected >128-bit local vector forms must fail closed."""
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
            for vec, ty, regs in invalid_specs:
                op = f"{dirm}{qual}.local{vec}.{ty}"
                body = f'"{op} {regs}, [%0];"' if dirm == "ld" else f'"{op} [%0], {regs};"'
                snippet = f'void bad(unsigned long long a) {{ {inline_ptx.MARKER} ("{{ .reg .b128 q0, q1, q2, q3; .reg .b64 l0, l1, l2, l3; .reg .f64 d0, d1, d2, d3; " {body} " }}" :: "l"(a) : "memory"); }}\n'
                try:
                    inline_ptx.translate(snippet, strict=True)
                except inline_ptx.Refuse as exc:
                    assert "translation marker" not in str(exc), f"marker error: {exc}"
                    rejected += 1
                else:
                    raise AssertionError(f"illegal local vector form unexpectedly accepted: {op}")
    assert rejected == 24, f"expected 24 invalid forms rejected, got {rejected}"


def verify_per_form_map():
    pmap = json.loads((HERE / "per_form_map.json").read_text(encoding="utf-8"))
    s = pmap["summary"]
    assert s["ptxas_sm121a_accepted"] == 156
    assert s["ptxas_sm121a_rejected"] == 24
    assert s["translated_by_inline_ptx"] == 156
    assert s["executed_in_gb10_kernel"] == 156
    assert s["gb10_per_form_value_oracle"] == 156
    assert pmap["golden"]["bytes"] == GOLDEN_BYTES
    assert {r["form"] for r in pmap["accepted_forms"]} == set(inline_ptx.LOCAL_LDST)
    slot_to_form = {r["slot_index"]: r["form"] for r in pmap["accepted_forms"] if r["form"].startswith("ld")}
    return pmap["golden"]["sha256"], slot_to_form


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(THREADS):
        for s in range(SLOTS_PER_THREAD):
            off = (t * SLOTS_PER_THREAD + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                label = slot_to_form.get(s, f"isolation_slot_{s}")
                raise AssertionError(
                    f"GB10 per-form mismatch order={order} thread={t} slot={s} ({label}): "
                    f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
                )


def main():
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>", file=sys.stderr)
        return 2
    compiler, lib, opt_level = sys.argv[1], sys.argv[2], sys.argv[3]

    assert len(inline_ptx.LOCAL_LDST) == 156
    golden_sha, slot_to_form = verify_per_form_map()
    check_rejected_24()

    golden = (HERE / "gb10_golden.bin").read_bytes()
    assert len(golden) == GOLDEN_BYTES
    assert hashlib.sha256(golden).hexdigest() == golden_sha

    src_text = (HERE / "run.cu").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ptx_local_ldst_") as td:
        workdir = pathlib.Path(td)
        exe = compile_and_link(compiler, lib, opt_level, HERE / "run.cu", workdir, "clean")

        for order in ("forward", "reverse", "interleaved"):
            out_bin = workdir / f"emu_{order}.out"
            env = os.environ.copy()
            env["CUDA_EMU_ORDER"] = order
            subprocess.run([str(exe), str(out_bin)], check=True, env=env)
            diff_per_form(out_bin.read_bytes(), golden, slot_to_form, order)

        for flag in ("--non-local-global", "--misaligned-v4", "--misaligned-b128"):
            proc = subprocess.run([str(exe), flag], capture_output=True, text=True)
            if proc.returncode >= 0 or -proc.returncode != signal.SIGABRT:
                raise AssertionError(f"expected SIGABRT for {flag}, got rc={proc.returncode}")

        faults = [
            (
                "s8_sign_ext_to_u8",
                'asm volatile("ld" QUAL ".local.s8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");',
                'asm volatile("ld" QUAL ".local.u8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");',
            ),
            (
                "v2_b32_lane_swap",
                'asm volatile("ld" QUAL ".local.v2.b32 {%0, %1}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory");',
                'asm volatile("ld" QUAL ".local.v2.b32 {%1, %0}, [%2];" : "=r"(s0), "=r"(s1) : "l"(a64) : "memory");',
            ),
            (
                "v4_u32_elem_swap",
                'asm volatile("ld" QUAL ".local.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory");',
                'asm volatile("ld" QUAL ".local.v4.u32 {%0, %2, %1, %3}, [%4];" : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "l"(a64) : "memory");',
            ),
            (
                "f32_snan_payload",
                'const float f32_in = u2f(0x7f800001u | (static_cast<uint32_t>(TID) << 4));',
                'const float f32_in = u2f(0x7fc00001u | (static_cast<uint32_t>(TID) << 4));',
            ),
            (
                "volatile_isolation_tag_swap",
                'asm volatile("st.volatile.local.v2.u64 [%0], {%1, %2};" :: "l"(laddr), "l"(tag1), "l"(tag0) : "memory");',
                'asm volatile("st.volatile.local.v2.u64 [%0], {%1, %2};" :: "l"(laddr), "l"(tag0), "l"(tag1) : "memory");',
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
        f"PASS: 156/156 sm_121a plain+.volatile local ld/st forms verified per-form vs GB10 "
        f"(40,960 B non-aliased, sha256={golden_sha}, 3 orders, 24/24 invalid rejected, 3/3 traps, 5/5 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
