#!/usr/bin/env python3
"""Day-1 per-form GB10 parity + provenance + fail-closed + planted-fault checker for PTX-ATOM-SCALAR-01.

Verifies all 126 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.12 plain integer
scalar atom & red forms across {global, shared, shared::cta} against the frozen
2x-captured per-form GB10 golden (gpuq gate 1070, 64,656 B = 32 threads x 126
non-aliased Rec128 + 9 multi-lane contended Rec128, zero hash folding), validates
per_form_map.json, rejects all 198 invalid type combos fail-closed, verifies 2
runtime traps, 3 block execution orders, and 6 planted negative controls.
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

GOLDEN_SHA256 = "f3518a4853d1dc05248f20b82622632de5c96b7a2c1bd4e1ead677bf33e558f1"
THREADS = 32
FORMS = 126
CONTENDED = 9
REC_BYTES = 16
GOLDEN_BYTES = (THREADS * FORMS + CONTENDED) * REC_BYTES  # 64,656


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
        covered = set(report["lowered"]) & set(inline_ptx.ATOM_SCALAR)
        assert len(covered) == 126, f"expected all 126 ATOM_SCALAR forms executed, got {len(covered)}"
    ii_low.write_text(low, encoding="utf-8")
    bld = [
        compiler, "-x", "c++-cpp-output", "-std=c++20",
        f"-O{opt_level}",
        str(ii_low), "-x", "none", str(lib), "-pthread", "-o", str(exe),
    ]
    subprocess.run(bld, check=True)
    return exe


def check_invalid_198():
    """All 198 ptxas-rejected integer scalar atom/red type combos must fail closed."""
    ops_atom = ["add", "min", "max", "inc", "dec", "and", "or", "xor", "exch", "cas"]
    ops_red = ["add", "min", "max", "inc", "dec", "and", "or", "xor"]
    types = [("b32", "r"), ("u32", "r"), ("s32", "r"), ("b64", "l"), ("u64", "l"), ("s64", "l")]
    spaces = [("global", "l"), ("shared", "r"), ("shared::cta", "r")]
    rejected = 0
    for kind, ops in [("atom", ops_atom), ("red", ops_red)]:
        for sp, ak in spaces:
            for op in ops:
                for ty, vk in types:
                    full = f"{kind}.{sp}.{op}.{ty}"
                    if full in inline_ptx.ATOM_SCALAR:
                        continue
                    if kind == "atom" and op == "cas":
                        body = f'"{full} %0, [%1], %2, %3;" : "={vk}"(r) : "{ak}"(a), "{vk}"(c), "{vk}"(v)'
                    elif kind == "atom":
                        body = f'"{full} %0, [%1], %2;" : "={vk}"(r) : "{ak}"(a), "{vk}"(v)'
                    else:
                        body = f'"{full} [%0], %1;" :: "{ak}"(a), "{vk}"(v)'
                    snippet = f"void bad(unsigned long long a, unsigned long long c, unsigned long long v) {{ unsigned long long r=0; {inline_ptx.MARKER} ({body} : \"memory\"); }}\n"
                    try:
                        inline_ptx.translate(snippet, strict=True)
                    except inline_ptx.Refuse as exc:
                        assert "translation marker" not in str(exc), f"marker error: {exc}"
                        rejected += 1
                    else:
                        raise AssertionError(f"invalid form unexpectedly accepted: {full}")
    assert rejected == 198, f"expected 198 invalid forms rejected, got {rejected}"


def verify_per_form_map():
    pmap = json.loads((HERE / "per_form_map.json").read_text(encoding="utf-8"))
    assert pmap["summary"]["ptxas_sm121a_accepted"] == 126
    assert pmap["summary"]["ptxas_sm121a_rejected"] == 198
    assert pmap["summary"]["translated_by_inline_ptx"] == 126
    assert pmap["summary"]["executed_in_gb10_kernel"] == 126
    assert pmap["summary"]["gb10_per_form_value_oracle"] == 126
    assert pmap["golden"]["sha256"] == GOLDEN_SHA256
    assert pmap["golden"]["bytes"] == GOLDEN_BYTES
    assert {r["form"] for r in pmap["accepted_forms"]} == set(inline_ptx.ATOM_SCALAR)
    return {r["slot_index"]: r["form"] for r in pmap["accepted_forms"]}


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(THREADS):
        for s in range(FORMS):
            off = (t * FORMS + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                raise AssertionError(
                    f"GB10 per-form mismatch order={order} thread={t} slot={s} ({slot_to_form[s]}): "
                    f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
                )
    for c in range(CONTENDED):
        off = (THREADS * FORMS + c) * REC_BYTES
        if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
            raise AssertionError(
                f"GB10 contended mismatch order={order} contended_slot={c}: "
                f"got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}"
            )


def main():
    if len(sys.argv) < 4:
        print(f"usage: {sys.argv[0]} <compiler> <libcuda_emulator_sim> <opt_level>", file=sys.stderr)
        return 2
    compiler, lib, opt_level = sys.argv[1], sys.argv[2], sys.argv[3]

    assert len(inline_ptx.ATOM_SCALAR) == 126
    slot_to_form = verify_per_form_map()
    check_invalid_198()

    golden = (HERE / "gb10_golden.bin").read_bytes()
    assert len(golden) == GOLDEN_BYTES
    assert hashlib.sha256(golden).hexdigest() == GOLDEN_SHA256

    src_text = (HERE / "run.cu").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ptx_atom_scalar_") as td:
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
                "signed_min_to_unsigned",
                'asm volatile("atom.global.min.s32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");',
                'asm volatile("atom.global.min.u32 %0, [%1], %2;" : "=r"(old) : "l"(gl_addr), "r"(val) : "memory");',
            ),
            (
                "signed_max_s64_to_u64",
                'asm volatile("atom.shared.max.s64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");',
                'asm volatile("atom.shared.max.u64 %0, [%1], %2;" : "=l"(old) : "r"(sh_addr), "l"(val) : "memory");',
            ),
            (
                "inc_to_dec",
                'asm volatile("atom.shared::cta.inc.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");',
                'asm volatile("atom.shared::cta.dec.u32 %0, [%1], %2;" : "=r"(old) : "r"(sh_addr), "r"(val) : "memory");',
            ),
            (
                "cas_cmp_corrupted",
                'asm volatile("atom.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(cmp), "l"(val) : "memory");',
                'asm volatile("atom.global.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(gl_addr), "l"(val), "l"(val) : "memory");',
            ),
            (
                "red_and_to_or",
                'asm volatile("red.shared.and.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");',
                'asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(sh_addr), "r"(val) : "memory");',
            ),
            (
                "contended_cas_loop_delta",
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
        f"PASS: 126/126 sm_121a plain integer scalar atom/red forms verified per-form vs GB10 "
        f"(64,656 B non-aliased + 9 contended, sha256={GOLDEN_SHA256}, 3 orders, 198/198 invalid rejected, 2/2 traps, 6/6 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
