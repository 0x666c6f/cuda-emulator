#!/usr/bin/env python3
"""Day-1 per-form GB10 parity + provenance + fail-closed + planted-fault checker for PTX-GLOBAL-LDST-01.

Verifies all 172 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 plain and
.volatile global scalar, .v2, .v4, .b128, and Blackwell 256-bit .v4.{b64,u64,s64,f64}
ld/st forms (171 new in GLOBAL_LDST + existing ld.global.u32 in LOADS) against
the frozen 2x-captured per-form GB10 golden (92,160 B = 32 threads x 90 non-aliased
32-byte Rec256 slots, zero hash folding), validates per_form_map.json, rejects all
8 illegal {v2,v4}.b128 forms fail-closed, verifies 3 runtime traps (null, 16B, 32B),
3 block execution orders, and 6 planted negative controls.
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
SLOTS_PER_THREAD = 90
REC_BYTES = 32
GOLDEN_BYTES = THREADS * SLOTS_PER_THREAD * REC_BYTES  # 92,160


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
        covered_new = set(report["lowered"]) & set(inline_ptx.GLOBAL_LDST)
        assert len(covered_new) == 171, f"expected all 171 GLOBAL_LDST forms executed, got {len(covered_new)}"
        assert "ld.global.u32" in report["lowered"], "expected ld.global.u32 also executed"
    ii_low.write_text(low, encoding="utf-8")
    bld = [
        compiler, "-x", "c++-cpp-output", "-std=c++20",
        f"-O{opt_level}",
        str(ii_low), "-x", "none", str(lib), "-pthread", "-o", str(exe),
    ]
    subprocess.run(bld, check=True)
    return exe


def check_rejected_8():
    """All 8 ptxas-rejected {v2,v4}.b128 global forms must fail closed."""
    rejected = 0
    for dirm in ("ld", "st"):
        for qual in ("", ".volatile"):
            for vec, regs in ((".v2", "{q0, q1}"), (".v4", "{q0, q1, q2, q3}")):
                op = f"{dirm}{qual}.global{vec}.b128"
                body = f'"{op} {regs}, [%0];"' if dirm == "ld" else f'"{op} [%0], {regs};"'
                snippet = f'void bad(unsigned long long a) {{ {inline_ptx.MARKER} ("{{ .reg .b128 q0, q1, q2, q3; " {body} " }}" :: "l"(a) : "memory"); }}\n'
                try:
                    inline_ptx.translate(snippet, strict=True)
                except inline_ptx.Refuse as exc:
                    assert "translation marker" not in str(exc), f"marker error: {exc}"
                    rejected += 1
                else:
                    raise AssertionError(f"illegal global vector b128 form unexpectedly accepted: {op}")
    assert rejected == 8, f"expected 8 invalid forms rejected, got {rejected}"


def verify_per_form_map():
    pmap = json.loads((HERE / "per_form_map.json").read_text(encoding="utf-8"))
    s = pmap["summary"]
    assert s["ptxas_sm121a_accepted"] == 172
    assert s["new_in_global_ldst"] == 171
    assert s["existing_in_loads"] == 1
    assert s["ptxas_sm121a_rejected"] == 8
    assert s["blackwell_256bit_forms"] == 16
    assert s["executed_in_gb10_kernel"] == 172
    assert s["gb10_per_form_value_oracle"] == 172
    assert pmap["golden"]["bytes"] == GOLDEN_BYTES
    expected_all = set(inline_ptx.GLOBAL_LDST) | {"ld.global.u32"}
    assert {r["form"] for r in pmap["accepted_forms"]} == expected_all
    slot_to_form = {r["slot_index"]: r["form"] for r in pmap["accepted_forms"] if r["form"].startswith("ld")}
    return pmap["golden"]["sha256"], slot_to_form


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(THREADS):
        for s in range(SLOTS_PER_THREAD):
            off = (t * SLOTS_PER_THREAD + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                label = slot_to_form.get(s, f"handoff_slot_{s}")
                raise AssertionError(
                    f"GB10 per-form mismatch order={order} thread={t} slot={s} ({label}): "
                    f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
                )


def main():
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>", file=sys.stderr)
        return 2
    compiler, lib, opt_level = sys.argv[1], sys.argv[2], sys.argv[3]

    assert len(inline_ptx.GLOBAL_LDST) == 171
    golden_sha, slot_to_form = verify_per_form_map()
    check_rejected_8()

    golden = (HERE / "gb10_golden.bin").read_bytes()
    assert len(golden) == GOLDEN_BYTES
    assert hashlib.sha256(golden).hexdigest() == golden_sha

    src_text = (HERE / "run.cu").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ptx_global_ldst_") as td:
        workdir = pathlib.Path(td)
        exe = compile_and_link(compiler, lib, opt_level, HERE / "run.cu", workdir, "clean")

        for order in ("forward", "reverse", "interleaved"):
            out_bin = workdir / f"emu_{order}.out"
            env = os.environ.copy()
            env["CUDA_EMU_ORDER"] = order
            subprocess.run([str(exe), str(out_bin)], check=True, env=env)
            diff_per_form(out_bin.read_bytes(), golden, slot_to_form, order)

        for flag in ("--null-global", "--misaligned-b128", "--misaligned-256bit"):
            proc = subprocess.run([str(exe), flag], capture_output=True, text=True)
            if proc.returncode >= 0 or -proc.returncode != signal.SIGABRT:
                raise AssertionError(f"expected SIGABRT for {flag}, got rc={proc.returncode}")

        faults = [
            (
                "s8_sign_ext_to_u8",
                'asm volatile("ld" QUAL ".global.s8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");',
                'asm volatile("ld" QUAL ".global.u8 %0, [%1];" : "=r"(r_s8) : "l"(a64) : "memory");',
            ),
            (
                "blackwell_256bit_v4_u64_lane_swap",
                'asm volatile("ld" QUAL ".global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory");',
                'asm volatile("ld" QUAL ".global.v4.u64 {%0, %2, %1, %3}, [%4];" : "=l"(l0), "=l"(l1), "=l"(l2), "=l"(l3) : "l"(a64) : "memory");',
            ),
            (
                "blackwell_256bit_v4_f64_snan_corrupted",
                'double d0 = f64_in, d1 = u2d(0xfff0000000000003ULL | uint64_t(TID)), d2 = u2d(0x8000000000000000ULL), d3 = u2d(0x0000000000000001ULL | uint64_t(TID));',
                'double d0 = f64_in, d1 = u2d(0xfff8000000000003ULL | uint64_t(TID)), d2 = u2d(0x8000000000000000ULL), d3 = u2d(0x0000000000000001ULL | uint64_t(TID));',
            ),
            (
                "f32_snan_payload",
                'const float f32_in = u2f(0x7f800001u | (static_cast<uint32_t>(TID) << 4));',
                'const float f32_in = u2f(0x7fc00001u | (static_cast<uint32_t>(TID) << 4));',
            ),
            (
                "volatile_256bit_handoff_peer_to_self",
                'asm volatile("ld.volatile.global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(peer_g) : "memory");',
                'asm volatile("ld.volatile.global.v4.u64 {%0, %1, %2, %3}, [%4];" : "=l"(r0), "=l"(r1), "=l"(r2), "=l"(r3) : "l"(my_g) : "memory");',
            ),
            (
                "volatile_b128_handoff_peer_to_self",
                'asm volatile("{\\n\\t.reg .b128 q;\\n\\tld.volatile.global.b128 q, [%2];\\n\\tmov.b128 {%0, %1}, q;\\n\\t}" : "=l"(r0), "=l"(r1) : "l"(peer_g) : "memory");',
                'asm volatile("{\\n\\t.reg .b128 q;\\n\\tld.volatile.global.b128 q, [%2];\\n\\tmov.b128 {%0, %1}, q;\\n\\t}" : "=l"(r0), "=l"(r1) : "l"(my_g) : "memory");',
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
        f"PASS: 172/172 sm_121a plain+.volatile global ld/st forms (incl. 16 Blackwell 256-bit) verified per-form vs GB10 "
        f"(92,160 B non-aliased, sha256={golden_sha}, 3 orders, 8/8 invalid rejected, 3/3 traps, 6/6 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
