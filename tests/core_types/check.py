# SPDX-License-Identifier: Apache-2.0
"""check.py CXX: CUDA_EMU_CORE_TYPES_ONLY leaves the host's runtime API out of the emulator's headers, and nothing else.

    without it   every header has the API, as before
    with it      no kernel header reads it, the types are the same, and cuda_runtime.h, before or after them, still gives all of it"""
import concurrent.futures, pathlib, subprocess, sys, tempfile

EMU = pathlib.Path(__file__).resolve().parents[2] / "emu"
API = ("cuda_runtime.h", "cuda_runtime_api.h", "driver_types.h")
ONLY = "-DCUDA_EMU_CORE_TYPES_ONLY"
KERNEL = ["cuda_emu.h", "cuda_builtins.h", "half.h", "cuda_bf16.h", "small_float.h", "cuda_fp4.h", "cuda_fp6.h", "cuda_fp8.h", "fp32_pairs.h",
          "cluster.h", "atomics.h", "api.h", "bulk.h", "mxf4_emu.h", "cooperative_groups.h"]
TYPES = "".join(f"  {{sizeof({t}), alignof({t})}},\n" for t in "uint2 uint3 uint4 float2 float4 dim3".split())
SIZES = "#include <cuda_emu.h>\n#include <stdio.h>\nstatic const size_t all[][2] = {\n" + TYPES + "};\n" \
        "int main() { for (auto& a : all) printf(\"%zu %zu \", a[0], a[1]); dim3 d(7); printf(\"%u %u %u\", d.x, d.y, d.z); }\n"
CALL = "int main() { void* p; return cudaMalloc(&p, 4) != cudaSuccess; }\n"
BLOCK = "void g(int* p) { *p = gridDim.x + blockDim.x; }\n"  # both are still the kernel's own names
EMPTY = "int main() { cudaLaunchConfig_t c{}; return c.numAttrs; }\n"
LAUNCH = "static void k(int) {}\nint main() { cudaLaunchConfig_t c{}; c.gridDim = c.blockDim = dim3(1); return cudaLaunchKernelEx(&c, k, 1); }\n"


def main(cxx):
    work = tempfile.TemporaryDirectory()
    base = [cxx, "-std=c++17", "-w", "-ffp-contract=off", "-fno-strict-aliasing", f"-I{EMU}", f"-I{EMU / 'include'}", "-x", "c++", "-"]

    def run(text, *flags): return subprocess.run(base[:1] + list(flags) + base[1:], input=text, capture_output=True, text=True, timeout=120)

    def reads(header, *flags):
        p = run(f"#include <{header}>\n", "-M", *flags)
        assert p.returncode == 0, p.stderr
        return sorted({pathlib.Path(x).name for x in p.stdout.split() if pathlib.Path(x).name in API and str(EMU) in x})

    def sizes(name, *flags):
        exe = f"{work.name}/{name}"
        # sizes alone, so that no library is needed
        p = run(SIZES, "-c", "-o", exe + ".o", *flags)
        assert p.returncode == 0, p.stderr
        table = subprocess.run(["objcopy", "-O", "binary", "--only-section=.rodata*", exe + ".o", exe], capture_output=True, text=True)
        assert table.returncode == 0, table.stderr
        data = pathlib.Path(exe).read_bytes()
        assert data, "no table"
        return data

    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for h in KERNEL:
            for v in ((), ("-DCUDA_EMU_ENABLE_VECTORS",)):
                jobs[f"{h} {' '.join(v)}: has the API"] = pool.submit(lambda h=h, v=v: reads(h, *v) == sorted(API))
                jobs[f"{h} {' '.join(v)}: reads no API"] = pool.submit(lambda h=h, v=v: reads(h, ONLY, *v) == [])
        for v in ((), ("-DCUDA_EMU_ENABLE_VECTORS",)):
            n = len(v)
            jobs[f"the same types {n}"] = pool.submit(lambda n=n, v=v: sizes(f"a{n}", *v) == sizes(f"b{n}", ONLY, *v))
        syntax = "-fsyntax-only"
        jobs["a caller without the flag"] = pool.submit(lambda: run("#include <cuda_emu.h>\n" + CALL, syntax).returncode == 0)
        jobs["cuda_runtime.h gives the API"] = pool.submit(lambda: run("#include <cuda_runtime.h>\n#include <cuda_builtins.h>\n" + CALL, syntax, ONLY).returncode == 0)
        jobs["and after the emulator's header"] = pool.submit(lambda: run("#include <cuda_emu.h>\n#include <cuda_runtime.h>\n" + CALL, syntax, ONLY).returncode == 0)
        jobs["a caller without the header stops"] = pool.submit(lambda: "cudaMalloc" in run("#include <cuda_emu.h>\n" + CALL, syntax, ONLY).stderr)
        jobs["cuda_runtime.h after the names of cuda_builtins.h"] = pool.submit(lambda: run("#include <cuda_builtins.h>\n#include <cuda_runtime.h>\n" + CALL + BLOCK, syntax, ONLY).returncode == 0)
        for h in ("", "#include <cuda_builtins.h>\n"):
            for f in ((), (ONLY,)):
                jobs[f"a launch {h.strip()} {' '.join(f)}"] = pool.submit(lambda h=h, f=f: run(h + "#include <launch_ex.h>\n" + (LAUNCH if not h else BLOCK + EMPTY), syntax, *f).returncode == 0)
        bad = [name for name, job in jobs.items() if not job.result()]
    for name in bad: print("WRONG:", name)
    print(f"{len(jobs) - len(bad)} of {len(jobs)} right")
    return bool(bad)


sys.exit(main(sys.argv[1]))
