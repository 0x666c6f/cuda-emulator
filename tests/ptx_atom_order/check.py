#!/usr/bin/env python3
"""Day-1 per-form GB10 parity + provenance + fail-closed + planted-fault checker for PTX-ATOM-ORDER-01.

Verifies all 1,170 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.12 memory-ordered
& scoped integer scalar atom (828) & red (342) forms against the frozen 2x-captured
per-form GB10 golden (gpuq gate 1080, 299,712 B = 16 lanes x 1,170 non-aliased
Rec128 + 12 cross-lane ordering & 32-lane contended Rec128, zero hash folding),
validates per_form_map.json, rejects all 342 illegal red.{acquire,acq_rel}.* forms
fail-closed, verifies 2 runtime traps, 3 block orders, and 6 planted controls.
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

GOLDEN_SHA256 = "14f3155beff4c1ec33cb9442dee6d3ca354e2aa28b82d77a63521b8b17d72157"
RECORD_LANES = 16
FORMS = 1170
CONTENDED = 12
REC_BYTES = 16
GOLDEN_BYTES = (RECORD_LANES * FORMS + CONTENDED) * REC_BYTES  # 299,712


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
        covered = set(report["lowered"]) & set(inline_ptx.ATOM_ORDER)
        assert len(covered) == 1170, f"expected all 1170 ATOM_ORDER forms executed, got {len(covered)}"
    ii_low.write_text(low, encoding="utf-8")
    bld = [
        compiler, "-x", "c++-cpp-output", "-std=c++20",
        f"-O{opt_level}",
        str(ii_low), "-x", "none", str(lib), "-pthread", "-o", str(exe),
    ]
    subprocess.run(bld, check=True)
    return exe


def check_rejected_342():
    """All 342 illegal red.{acquire,acq_rel}.{cta,gpu,sys}.{global,shared,shared::cta}.* must fail closed."""
    red_ops = [
        ("add", [("u32", "r"), ("s32", "r"), ("u64", "l")]),
        ("min", [("u32", "r"), ("s32", "r"), ("u64", "l"), ("s64", "l")]),
        ("max", [("u32", "r"), ("s32", "r"), ("u64", "l"), ("s64", "l")]),
        ("inc", [("u32", "r")]),
        ("dec", [("u32", "r")]),
        ("and", [("b32", "r"), ("b64", "l")]),
        ("or",  [("b32", "r"), ("b64", "l")]),
        ("xor", [("b32", "r"), ("b64", "l")]),
    ]
    rejected = 0
    for sem in ("acquire", "acq_rel"):
        for sc in ("cta", "gpu", "sys"):
            for sp, ak in (("global", "l"), ("shared", "r"), ("shared::cta", "r")):
                for op, tys in red_ops:
                    for ty, vk in tys:
                        full = f"red.{sem}.{sc}.{sp}.{op}.{ty}"
                        snippet = f'void bad(unsigned long long a, unsigned long long v) {{ {inline_ptx.MARKER} ("{full} [%0], %1;" :: "{ak}"(a), "{vk}"(v) : "memory"); }}\n'
                        try:
                            inline_ptx.translate(snippet, strict=True)
                        except inline_ptx.Refuse as exc:
                            assert "translation marker" not in str(exc), f"marker error: {exc}"
                            rejected += 1
                        else:
                            raise AssertionError(f"illegal red ordering unexpectedly accepted: {full}")
    assert rejected == 342, f"expected 342 illegal red orderings rejected, got {rejected}"


def verify_per_form_map():
    pmap = json.loads((HERE / "per_form_map.json").read_text(encoding="utf-8"))
    s = pmap["summary"]
    assert s["ptxas_sm121a_accepted"] == 1170
    assert s["ptxas_sm121a_rejected_illegal_red_ordering"] == 342
    assert s["translated_by_inline_ptx"] == 1170
    assert s["executed_in_gb10_kernel"] == 1170
    assert s["gb10_per_form_value_oracle"] == 1170
    assert s["gb10_cta_ordered_cross_lane_verified"] == 264
    assert s["gb10_single_gpu_scope_unfalsifiable"] == 528
    assert s["gb10_value_only_relaxed"] == 378
    assert pmap["golden"]["sha256"] == GOLDEN_SHA256
    assert pmap["golden"]["bytes"] == GOLDEN_BYTES
    assert {r["form"] for r in pmap["accepted_forms"]} == set(inline_ptx.ATOM_ORDER)
    return {r["slot_index"]: r["form"] for r in pmap["accepted_forms"]}


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(RECORD_LANES):
        for s in range(FORMS):
            off = (t * FORMS + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                raise AssertionError(
                    f"GB10 per-form mismatch order={order} lane={t} slot={s} ({slot_to_form[s]}): "
                    f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
                )
    for c in range(CONTENDED):
        off = (RECORD_LANES * FORMS + c) * REC_BYTES
        if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
            raise AssertionError(
                f"GB10 contended/handoff mismatch order={order} slot={c}: "
                f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
            )


def main():
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>", file=sys.stderr)
        return 2
    compiler, lib, opt_level = sys.argv[1], sys.argv[2], sys.argv[3]

    assert len(inline_ptx.ATOM_ORDER) == 1170
    slot_to_form = verify_per_form_map()
    check_rejected_342()

    golden = (HERE / "gb10_golden.bin").read_bytes()
    assert len(golden) == GOLDEN_BYTES
    assert hashlib.sha256(golden).hexdigest() == GOLDEN_SHA256

    src_text = (HERE / "run.cu").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ptx_atom_order_") as td:
        workdir = pathlib.Path(td)
        exe = compile_and_link(compiler, lib, opt_level, HERE / "run.cu", workdir, "clean")

        for order in ("forward", "reverse", "interleaved"):
            out_bin = workdir / f"emu_{order}.out"
            env = os.environ.copy()
            env["CUDA_EMU_ORDER"] = order
            subprocess.run([str(exe), str(out_bin)], check=True, env=env)
            diff_per_form(out_bin.read_bytes(), golden, slot_to_form, order)

        for flag in ("--null-global", "--misaligned-u64"):
            proc = subprocess.run([str(exe), flag], capture_output=True, text=True)
            if proc.returncode >= 0 or -proc.returncode != signal.SIGABRT:
                raise AssertionError(f"expected SIGABRT for {flag}, got rc={proc.returncode}")

        faults = [
            (
                "cta_release_acquire_handoff_payload",
                'uint64_t prev64 = 0, v0 = 0x1122334455667788ULL, v1 = 0x99aabbccddeeff01ULL;',
                'uint64_t prev64 = 0, v0 = 0x1122334455667780ULL, v1 = 0x99aabbccddeeff01ULL;',
            ),
            (
                "cta_acq_rel_cas_wrong_expected",
                'asm volatile("atom.acq_rel.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(prev32) : "r"(h2), "r"(z32), "r"(v2) : "memory");',
                'asm volatile("atom.acq_rel.cta.shared.cas.b32 %0, [%1], %2, %3;" : "=r"(prev32) : "r"(h2), "r"(v2), "r"(v2) : "memory");',
            ),
            (
                "signed_min_to_unsigned",
                'asm volatile("atom.acq_rel.gpu.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");',
                'asm volatile("atom.acq_rel.gpu.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");',
            ),
            (
                "inc_to_dec_wraparound",
                'asm volatile("atom.release.cta.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");',
                'asm volatile("atom.release.cta.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");',
            ),
            (
                "red_release_and_to_or",
                'asm volatile("red.release.sys.shared.and.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");',
                'asm volatile("red.release.sys.shared.or.b64 [%0], %1;" :: "r"(sh_addr), "l"(val) : "memory");',
            ),
            (
                "contended_acq_rel_cas_loop_delta",
                'uint32_t desired = expected + uint32_t(tid + 1);',
                'uint32_t desired = expected + uint32_t(tid + 2);',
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
        f"PASS: 1,170/1,170 sm_121a ordered integer scalar atom/red forms verified per-form vs GB10 "
        f"(299,712 B non-aliased + 12 handoff/contended, sha256={GOLDEN_SHA256}, 3 orders, 342/342 illegal red rejected, 2/2 traps, 6/6 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
