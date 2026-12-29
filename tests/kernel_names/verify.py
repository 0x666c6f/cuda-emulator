"""python3 -IB verify.py CXX      what the two switches change, and what they leave alone. No toolkit required."""
import pathlib, re, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLOAT4, NOINLINE = "-DCUDA_EMU_MAKE_FLOAT4", "-DCUDA_EMU_NOINLINE"


def verify(cxx, tmp):
    flags = [cxx, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init"]
    include = ["-I", CORE, "-I", CORE / "include"]

    def compiles(want, source, *switches, first=()):
        """want: None, or a part of the error"""
        f = tmp / "source.cpp"; f.write_text(source)
        p = subprocess.run([*flags, *first, *include, *switches, "-fsyntax-only", f], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        if (p.returncode == 0) != (want is None) or want and not re.search(want, p.stderr): sys.exit(f"not as expected with {switches}:\n{source}\n{p.stderr[:1500]}")

    vector = '#include "cuda_builtins.h"\nfloat4 f() { return make_float4(1.0f, 2.0f, 3.0f, 4.0f); }\n'
    qualifier = '#include "cuda_builtins.h"\n__device__ __noinline__ int f() { return 1; }\n'
    others = ["-DCUDA_EMU_MAKE_UINT4", "-DCUDA_EMU_TRAP"]
    # off by default, and each switch is only its own name
    for on in ([], others, [NOINLINE]): compiles("make_float4.* was not declared", vector, *on)
    for on in ([], others, [FLOAT4]): compiles("__noinline__.* does not name a type", qualifier, *on)
    compiles(None, vector, FLOAT4); compiles(None, qualifier, NOINLINE); compiles(None, vector + qualifier.replace("f()", "g()"), FLOAT4, NOINLINE)
    # a caller with names of its own keeps them while the switches are off
    own = '#include "cuda_builtins.h"\nstatic inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n#define __noinline__ __attribute__((noinline))\n__noinline__ float4 f() { return make_float4(1, 2, 3, 4); }\n'
    compiles(None, own); compiles("redefinition of .*make_float4", own, FLOAT4)
    # the emulator's own headers compile behind the macro, and a header of the C++ library in front of it
    rest = "".join(f'#include "{p.name}"\n' for p in sorted(CORE.glob("*.h")) if p.name not in ("cuda_emu.h", "cuda_builtins.h", "ptx_traps.h", "fp16_family.h", "nvcc.h")) + '#include "ptx_traps.h"\n'
    compiles(None, '#include "cuda_builtins.h"\n' + rest, NOINLINE); compiles(None, "#include <string>\n#include <regex>\n" + qualifier, NOINLINE)
    # what CUDA_SCOPE.md warns of. A C++ library that has no such attribute left would let this compile: then the warning can go
    trap = '#include "cuda_builtins.h"\n__attribute__((__noinline__)) int f() { return 1; }\n'
    compiles(None, trap); compiles("error", trap, NOINLINE)
    print("off by default, one name for each switch, callers' own names stay, all headers of the emulator compile")

    def symbols(core):
        exe = tmp / "check"
        subprocess.run([*flags, "-Wno-attributes", "-I", core, "-I", core / "include", FLOAT4, NOINLINE, "-c", HERE / "check.cpp", "-o", exe], check=True)
        return subprocess.run(["nm", "-C", exe], check=True, capture_output=True, text=True).stdout

    apart = ("behind_static", "in_front", "of_a_template", "Holder::member")
    if missing := [n for n in ("kept_apart", *apart) if n not in symbols(CORE)]: sys.exit(f"inlined all the same: {missing}")
    # an empty macro, for which nothing else would fail
    fault = tmp / "emu"; fault.mkdir()
    for p in CORE.iterdir():
        if p.is_file(): (fault / p.name).write_text(p.read_text())
    (fault / "include").mkdir(); [(fault / "include" / p.name).write_text(p.read_text()) for p in (CORE / "include").iterdir()]
    header = (fault / "cuda_builtins.h").read_text(); line = "#define __noinline__ __attribute__((noinline))\n"
    if header.count(line) != 1: sys.exit("the definition is not where it was")
    (fault / "cuda_builtins.h").write_text(header.replace(line, "#define __noinline__\n"))
    if all(n in symbols(fault) for n in apart): sys.exit("an empty macro was not noticed")
    print("five functions stay functions at -O3, and an empty macro is noticed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work: verify(sys.argv[1], pathlib.Path(work))
