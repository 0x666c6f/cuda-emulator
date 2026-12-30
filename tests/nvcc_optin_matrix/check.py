#!/usr/bin/env python3
"""Relocated-consumer compile matrix for CUDA_EMU_ENABLE_VECTORS x CUDA_EMU_ENABLE_HALF_CLASSES
(with and without -include nvcc.h).

Usage:
  python3 -IB tests/nvcc_optin_matrix/check.py BUILD_DIR [CXX]

Installs the built package into a temporary prefix, checks package standalone integrity,
and runs 56 compile probes from a separate consumer directory with -H, verifying zero
source-tree header includes:
  - 13 probes: 2x2 flag matrix (default, VECTORS-only, HALF_CLASSES-only, both) + API 1 + ambiguity
  - 35 probes: 5 header include orders x 7 independence/default-off checks
  -  3 probes: explicit <vector_types.h> include-order contracts
  -  1 probe:  internal FP16/BF16 macro no-leak check
  -  4 probes: -include nvcc.h default (VECTORS on, HALF_CLASSES off), with HALF_CLASSES, and order guard
"""
import concurrent.futures
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1].resolve()
FLAGS = ["-std=c++17", "-w", "-fsyntax-only", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE"]


def run_probe(cxx, bundle_inc, consumer_dir, repo_str, label, src, extra_flags, expect_ok, expect_err=None):
    src_file = consumer_dir / f"{label.replace(':', '_').replace('/', '_')}.cpp"
    src_file.write_text(src)
    cmd = [
        cxx, *FLAGS, "-H",
        "-I", str(bundle_inc),
        "-I", str(bundle_inc / "include"),
        *extra_flags,
        str(src_file),
    ]
    p = subprocess.run(cmd, cwd=str(consumer_dir), env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True)
    if repo_str in p.stderr:
        return f"FAIL [{label}]: included header from source tree {repo_str}\n{p.stderr[:1000]}"
    ok = (p.returncode == 0)
    if ok != expect_ok:
        return f"FAIL [{label}]: expected ok={expect_ok}, got rc={p.returncode}\n{p.stderr[:1000]}"
    if expect_err and expect_err not in p.stderr:
        return f"FAIL [{label}]: expected diagnostic {expect_err!r}, got:\n{p.stderr[:1000]}"
    return None


def build_jobs():
    jobs = []
    vec_flags = ["-DCUDA_EMU_ENABLE_VECTORS"]
    half_flags = ["-DCUDA_EMU_ENABLE_HALF_CLASSES"]
    both_flags = ["-DCUDA_EMU_ENABLE_VECTORS", "-DCUDA_EMU_ENABLE_HALF_CLASSES"]

    # --- 1. 2x2 flag matrix (direct headers, without nvcc.h) ---
    jobs.append((
        "matrix:default:api1_ok",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        'void f() { half h{0x3C00}; (void)__half2float(h); __nv_bfloat16 b{0x3F80}; (void)__bfloat162float(b); }\n',
        [], True, None,
    ))
    jobs.append((
        "noleak:default:no_int3",
        '#include "cuda_builtins.h"\n#include <vector_types.h>\nvoid f() { int3 v{}; (void)v; }\n',
        [], False, None,
    ))
    jobs.append((
        "noleak:default:no_make_uchar4",
        '#include "cuda_builtins.h"\n#include <vector_functions.h>\nvoid f() { auto v = make_uchar4(1,2,3,4); (void)v; }\n',
        [], False, None,
    ))
    jobs.append((
        "noleak:default:no_half_class_ctor",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\nvoid f() { half h = 0.5f; (void)h; }\n',
        [], False, None,
    ))
    jobs.append((
        "noleak:default:no_bf16_class_ctor",
        '#include "cuda_builtins.h"\n#include <cuda_bf16.h>\nvoid f() { __nv_bfloat16 b = 0.5f; (void)b; }\n',
        [], False, None,
    ))

    jobs.append((
        "matrix:vectors_only:ok",
        '#include "cuda_builtins.h"\n#include <vector_types.h>\n#include <vector_functions.h>\n'
        'void f() { int3 a = make_int3(1,2,3); uchar4 b = make_uchar4(1,2,3,4); double2 d = make_double2(1.0,2.0); (void)a; (void)b; (void)d; }\n',
        vec_flags, True, None,
    ))
    jobs.append((
        "noleak:vectors_only:no_half_class",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\nvoid f() { half h = 0.5f; (void)h; }\n',
        vec_flags, False, None,
    ))
    jobs.append((
        "noleak:vectors_only:no_bf16_class",
        '#include "cuda_builtins.h"\n#include <cuda_bf16.h>\nvoid f() { __nv_bfloat16 b = 0.5f; (void)b; }\n',
        vec_flags, False, None,
    ))

    jobs.append((
        "matrix:half_only:ok",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        'void f() { half h = 0.5f; float x = float(h); half2 p{h, h}; __nv_bfloat16 b = 1.5f; __nv_bfloat162 q{b, b}; (void)x; (void)p; (void)q; }\n',
        half_flags, True, None,
    ))
    jobs.append((
        "noleak:half_only:no_int3",
        '#include "cuda_builtins.h"\n#include <vector_types.h>\nvoid f() { int3 v{}; (void)v; }\n',
        half_flags, False, None,
    ))
    jobs.append((
        "noleak:half_only:no_make_uchar4",
        '#include "cuda_builtins.h"\n#include <vector_functions.h>\nvoid f() { auto v = make_uchar4(1,2,3,4); (void)v; }\n',
        half_flags, False, None,
    ))
    jobs.append((
        "noleak:half_only:half_plus_float_ambiguous",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\nauto f(half h, float x) { return h + x; }\n',
        half_flags, False, None,
    ))

    jobs.append((
        "matrix:both:ok",
        '#include "cuda_builtins.h"\n#include <vector_types.h>\n#include <vector_functions.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        'void f() {\n'
        '  int3 a = make_int3(1,2,3);\n'
        '  float2 f2 = make_float2(1.0f, 2.0f);\n'
        '  half h = 0.5f; half2 h2 = __float22half2_rn(f2);\n'
        '  __nv_bfloat16 b = 1.5f; __nv_bfloat162 b2 = __float22bfloat162_rn(f2);\n'
        '  float2 out = __bfloat1622float2(b2);\n'
        '  (void)a; (void)h; (void)h2; (void)b; (void)out;\n'
        '}\n',
        both_flags, True, None,
    ))

    # --- 2. Per-include-order independence matrix (5 orders x 7 checks = 35 probes) ---
    orders = [
        ("fp16_bf16_runtime", "#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n"),
        ("bf16_fp16_runtime", "#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n#include <cuda_runtime.h>\n"),
        ("runtime_fp16_bf16", "#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"),
        ("builtins_bf16_fp16", '#include "cuda_builtins.h"\n#include <cuda_bf16.h>\n#include <cuda_fp16.h>\n'),
        ("builtins_fp16_bf16", '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'),
    ]
    body_both = (
        'void f() {\n'
        '  uchar4 u = make_uchar4(1,2,3,4);\n'
        '  half h = 0.5f; __nv_bfloat16 b = 1.5f;\n'
        '  half2 h2 = __floats2half2_rn(float(h), 2.0f);\n'
        '  __nv_bfloat162 b2 = __floats2bfloat162_rn(float(b), 3.0f);\n'
        '  (void)u; (void)h2; (void)b2;\n'
        '}\n'
    )
    body_vec_only = 'void f() { uchar4 u = make_uchar4(1,2,3,4); half h{0x3C00}; (void)u; (void)h; }\n'
    body_half_only = 'void f() { half h = 0.5f; __nv_bfloat16 b = 1.5f; (void)float(h); (void)float(b); }\n'
    body_need_vec = 'void f() { uchar4 u = make_uchar4(1,2,3,4); (void)u; }\n'
    body_need_half = 'void f() { half h = 0.5f; (void)h; }\n'
    for name, inc in orders:
        jobs.append((f"order:{name}:both_ok", inc + body_both, both_flags, True, None))
        jobs.append((f"order:{name}:vec_only_ok", inc + body_vec_only, vec_flags, True, None))
        jobs.append((f"order:{name}:vec_only_no_half", inc + body_need_half, vec_flags, False, None))
        jobs.append((f"order:{name}:half_only_ok", inc + body_half_only, half_flags, True, None))
        jobs.append((f"order:{name}:half_only_no_vec", inc + body_need_vec, half_flags, False, None))
        jobs.append((f"order:{name}:default_no_vec", inc + body_need_vec, [], False, None))
        jobs.append((f"order:{name}:default_no_half", inc + body_need_half, [], False, None))

    # --- 3. Explicit <vector_types.h> include-order contracts (3 probes) ---
    jobs.append((
        "order:vec_first_no_half_leak",
        "#include <vector_types.h>\n#include <vector_functions.h>\n#include <cuda_fp16.h>\n"
        "void f() { half h = 0.5f; (void)h; }\n",
        [], False, None,
    ))
    jobs.append((
        "order:fp16_before_vec_without_flag_rejected",
        "#include <cuda_fp16.h>\n#include <vector_types.h>\n",
        half_flags, False, "define CUDA_EMU_ENABLE_VECTORS for the whole build",
    ))
    jobs.append((
        "order:fp16_before_vec_with_both_flags_ok",
        "#include <cuda_fp16.h>\n#include <vector_types.h>\n#include <vector_functions.h>\n#include <cuda_bf16.h>\n" + body_both,
        both_flags, True, None,
    ))

    # --- 4. Internal macro no-leak control (1 probe) ---
    jobs.append((
        "noleak:internal_macros",
        '#include "cuda_builtins.h"\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        '#if defined(CUDA_EMU_FN) || defined(CUDA_EMU_T) || defined(CUDA_EMU_T2) || defined(CUDA_EMU_F)\n'
        '#error "internal fp16/bf16 macro leaked"\n'
        '#endif\n',
        both_flags, True, None,
    ))

    # --- 5. Behind -include nvcc.h (4 probes) ---
    jobs.append((
        "nvcc_h:default:vectors_on",
        '#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        'void f() { int3 a = make_int3(1,2,3); half h = __float2half_rn(0.5f); __nv_bfloat16 b = __float2bfloat16_rn(1.5f); (void)a; (void)h; (void)b; }\n',
        ["-include", "nvcc.h"], True, None,
    ))
    jobs.append((
        "noleak:nvcc_h:default_no_half_class",
        '#include <cuda_fp16.h>\nvoid f() { half h = 0.5f; (void)h; }\n',
        ["-include", "nvcc.h"], False, None,
    ))
    jobs.append((
        "nvcc_h:with_half_classes:both_ok",
        '#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n'
        'void f() {\n'
        '  int3 a = make_int3(1,2,3);\n'
        '  half h = 0.5f; __nv_bfloat16 b = 1.5f;\n'
        '  half2 h2 = __float22half2_rn(make_float2(float(h), 2.0f));\n'
        '  __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(float(b), 3.0f));\n'
        '  (void)a; (void)h2; (void)b2;\n'
        '}\n',
        ["-DCUDA_EMU_ENABLE_HALF_CLASSES", "-include", "nvcc.h"], True, None,
    ))
    jobs.append((
        "order:builtins_before_nvcc_h_rejected",
        '#include "cuda_builtins.h"\n#include "nvcc.h"\n',
        both_flags, False, "nvcc.h must come before every other header of the emulator",
    ))

    return jobs


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: check.py BUILD_DIR [CXX]")
    build_dir = pathlib.Path(sys.argv[1]).resolve()
    cxx = sys.argv[2] if len(sys.argv) > 2 else "g++"
    jobs = build_jobs()
    if len(jobs) != 56:
        sys.exit(f"expected 56 probes, found {len(jobs)}")
    repo_str = str(REPO)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        prefix = tmp_path / "install"
        consumer_dir = tmp_path / "consumer"
        consumer_dir.mkdir(parents=True)
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(REPO / "tools/check_core.py"), "--package", str(prefix)], check=True)
        bundle_inc = prefix / "include/cuda-emulator"
        with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            futs = [pool.submit(run_probe, cxx, bundle_inc, consumer_dir, repo_str, *j) for j in jobs]
            failures = [f.result() for f in futs if f.result()]
    if failures:
        print("\n".join(failures), file=sys.stderr)
        sys.exit(1)
    print(f"nvcc_optin_matrix: {len(jobs)}/{len(jobs)} relocated-consumer probes passed with {cxx} (zero source-tree includes)")


if __name__ == "__main__":
    main()
