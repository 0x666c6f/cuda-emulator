"""python3 -IB check.py PROGRAM                compares the program's sizes, alignments, places and answers with those of a GB10 in golden.txt
python3 -IB check.py --switches CXX        what CUDA_EMU_ENABLE_VECTORS changes and leaves alone, and that wrong types and functions are noticed
python3 -IB check.py --freeze OUTPUT       prints golden.txt from the output of a run on the GPU

golden.txt has a line for each type: size, alignment, places of x, y, z and w, the place behind a char in a struct and the size of that struct with a char at the end,
and the SHA-256 of the bytes that its make_ function gave for 4,096 inputs."""
import concurrent.futures, hashlib, os, pathlib, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
COUNT, TYPES = 4096, 59
ON = "-DCUDA_EMU_ENABLE_VECTORS"


def lines(out):
    at = 0
    while at < len(out):
        end = out.index(b"\n", at); facts = struct.unpack_from("<8I", out, end + 1); words = out[end + 33:end + 33 + 32 * COUNT]
        if len(words) != 32 * COUNT: sys.exit("the output ends early")
        yield " ".join([out[at:end].decode(), *map(str, facts), hashlib.sha256(words).hexdigest()])
        at = end + 33 + 32 * COUNT


def wrong(program):
    out = subprocess.run([program, str(COUNT)], stdout=subprocess.PIPE, check=True, timeout=60).stdout
    given, want = list(lines(out)), (HERE / "golden.txt").read_text().splitlines()
    if len(want) != TYPES or len(given) != TYPES: sys.exit(f"{len(given)} types here and {len(want)} of the GPU, not {TYPES}")
    return [f"{a}\n  is not the GPU's\n{b}" for a, b in zip(given, want) if a != b]


def switches(cxx, tmp):
    flags = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init"]
    env = dict(os.environ, LC_ALL="C")

    def compiles(want, source, *on):
        """want: None, or a part of the error"""
        p = subprocess.run([*flags, *on, "-I", CORE, "-I", CORE / "include", "-fsyntax-only", "-x", "c++", "-"], input=source, env=env, capture_output=True, text=True)
        if (p.returncode == 0) != (want is None) or want and want not in p.stderr: return f"not as expected with {on}:\n{source}\n{p.stderr[:1500]}"

    kernel = "#include <cuda_runtime.h>\n%s__global__ void k(int4* p, uint2* q) { p[0] = make_int4(1, 2, 3, 4); q[0] = make_uint2(1, 2); }\n"
    both = "#include <vector_types.h>\n#include <vector_functions.h>\n"
    own = '#include "cuda_builtins.h"\nstruct int4 { int x, y, z, w; };\nstruct alignas(4) short2 { short x, y; };\nstatic inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }\n'
    old = "#include <cuda_runtime.h>\nstatic_assert(alignof(uint2) == 4 && alignof(float2) == 4 && alignof(uint4) == 16 && alignof(float4) == 16);\n"
    warned = "#include <vector_types.h>\ndouble4 v;\n"
    every = "".join(f'#include "{h}"\n' for h in ("cuda_builtins.h", "half.h", "small_float.h", "launch_ex.h", "fp32_pairs.h")) + "#include <cuda_bf16.h>\n#include <cuda_fp8.h>\n"
    all_of_it = [
        ("'int4' was not declared", kernel % ""), (None, kernel % "", ON), (None, kernel % both, ON), (None, own), ("redefinition of 'struct int4'", own, ON), (None, old),
        (None, both + kernel % ""), (None, both + every), (None, every, ON), (None, every, ON, "-DCUDA_EMU_MAKE_UINT4", "-DCUDA_EMU_MAKE_FLOAT4", "-DCUDA_EMU_SHORT2"),
        ("define CUDA_EMU_ENABLE_VECTORS for the whole build", kernel % both), ("use double4_16a or double4_32a", warned), (None, warned, "-D__NV_NO_VECTOR_DEPRECATION_DIAG")]

    def fault(at, name, old, new):
        """The same program with one thing wrong. The static_asserts of cases.h go, so that the GPU's answers have to tell."""
        core = tmp / str(at); (core / "include").mkdir(parents=True)
        for p in CORE.rglob("*.*"): (core / p.relative_to(CORE)).write_text(p.read_text())
        text = (core / "include" / name).read_text()
        if text.count(old) != 1: return f"{old} is {text.count(old)} times in {name}"
        (core / "include" / name).write_text(text.replace(old, new))
        subprocess.run([*flags, "-w", ON, "-Dstatic_assert(...)=", "-I", core, "-I", core / "include", HERE / "check.cpp", core / "cuda_emu.cpp", core / "api.cpp", "-pthread", "-o", core / "check"], check=True)
        found = wrong(core / "check")
        if len(found) != 1: return f"{old} as {new}: {len(found)} types differ, not 1"

    faults = [("vector_types.h", "struct alignas(8) float2", "struct alignas(4) float2"), ("vector_types.h", "struct alignas(32) double4_32a", "struct alignas(16) double4_32a"),
              ("vector_functions.h", "make_short3(short x, short y, short z) { return {x, y, z}", "make_short3(short x, short y, short z) { return {x, z, y}"),
              ("vector_functions.h", "make_float1(float x) { return {x}", "make_float1(float x) { return {x + 0.0f}"),
              ("vector_types.h", "z(v.z) {}", "z(1) {}")]
    with concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [pool.submit(compiles, *a) for a in all_of_it] + [pool.submit(fault, i, *f) for i, f in enumerate(faults)]
        if bad := [j.result() for j in jobs if j.result()]: sys.exit("\n".join(bad))
    print(f"{len(all_of_it)} sources compile or not as they should, {len(faults)} faults noticed")


def main():
    if sys.argv[1] == "--freeze": print(*lines(pathlib.Path(sys.argv[2]).read_bytes()), sep="\n"); return 0
    if sys.argv[1] == "--switches":
        with tempfile.TemporaryDirectory() as tmp: switches(sys.argv[2], pathlib.Path(tmp))
        return 0
    bad = wrong(sys.argv[1]); print(*bad, f"{TYPES} types with {COUNT:,} inputs each, {len(bad)} not as on the GPU", sep="\n")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
