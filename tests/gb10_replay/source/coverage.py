"""python3 -IB coverage.py CXX DECLARATIONS OUT      that OUT/cases.inc calls each declaration once, and that faults in it are found. No CUDA and no emulator.
Every declaration becomes a function of the same name and parameters whose result is a type of its own number. The compiler picks the overload, as it does for the kernel, and the program prints
which number each case got. So a wrong name, a wrong argument type, a case left out and one there twice all show, whatever the numbers in cases.inc say."""
import collections, concurrent.futures, pathlib, re, subprocess, sys, tempfile

TYPES = """#include <cstddef>
#include <cstdio>
#include <type_traits>
#include <utility>
struct half { short a; }; struct half2 { int a; }; struct __nv_bfloat16 { short a; }; struct __nv_bfloat162 { int a; };
struct __half_raw { short a; }; struct __half2_raw { int a; }; struct __nv_bfloat16_raw { short a; }; struct __nv_bfloat162_raw { int a; };
struct float2 { float x; }; struct double2 { double x; }; struct float4 { float x; }; struct uint2 { int x; }; struct uint4 { int x; }; struct short2 { short x; }; struct dim3 { int x; };
struct char2 { int x; }; struct char4 { int x; }; struct uchar2 { int x; }; struct uchar4 { int x; }; struct short4 { int x; }; struct ushort2 { int x; }; struct ushort4 { int x; }; struct int2 { int x; }; struct int4 { int x; }; struct longlong2 { int x; }; struct ulonglong2 { int x; };
enum cudaRoundMode {}; enum __nv_saturation_t {}; enum __nv_fp8_interpretation_t {}; enum __nv_fp6_interpretation_t {}; enum __nv_fp4_interpretation_t {};
typedef unsigned char __nv_fp8_storage_t, __nv_fp6_storage_t, __nv_fp4_storage_t, __nv_fp4x2_storage_t; typedef unsigned short __nv_fp8x2_storage_t, __nv_fp6x2_storage_t;
typedef unsigned long long word_t; struct dims { unsigned x; };
template <int N> struct Tag { static constexpr int number = N; };
template <int N> Tag<N> operator-(Tag<N>, size_t);   // the distance of two addresses
template <class T, int K> T arg(const word_t*); template <class T> T wide(const word_t*); template <class T> T few(word_t, word_t); template <class T> T sometimes(const word_t*, T); template <class T> const T* at(const word_t*);
"""
LOCALS = "const word_t* in = nullptr; word_t* together = nullptr; word_t common = 0; size_t origin = 0; int lane = 0, warp = 0; dims threadIdx{}, blockDim{}; int flag = 0; bool first = false, second = false; const void *own = nullptr, *shared = nullptr, *place = nullptr; unsigned peer = 0, mask = 0;"
KINDS = """#define SEEN(...) printf("%d\\n", decltype(__VA_ARGS__)::number);
#define VALUE(i, R, ...) SEEN(__VA_ARGS__)
#define FLAG(i, R, ...) SEEN(__VA_ARGS__)
#define ATOMIC(i, R, T, ...) { T* cell = nullptr; T before{}; (void)cell, (void)before; SEEN(__VA_ARGS__) }
#define ORDER(i, among, n, ...) SEEN(__VA_ARGS__)
#define NOVALUE(i, ...) SEEN(__VA_ARGS__)
#define MAP(i, R, ...) SEEN(__VA_ARGS__)
#define CAST(i, R, ...) SEEN(__VA_ARGS__)
#define ARRIVE(i, R, ...) SEEN(__VA_ARGS__)
#define WAIT(i, R, ...) SEEN(__VA_ARGS__)
#define RELAXED(i, R, ...) SEEN(__VA_ARGS__)
"""


def reached(cxx, rows, cases, tmp):
    """the numbers of the declarations that the cases call, in order; or the error of the compiler"""
    # an argument of another type than declared goes to the deleted template, and is an error
    src = TYPES + "".join(f"template <class... A> void {n}(A...) = delete;\n" for n in sorted({r[2] for r in rows})) + "".join(f"Tag<{i}> {n}({a});\n" for i, (_, _, n, a, _) in enumerate(rows)) + KINDS
    lines = [l for l in cases if not l.startswith("#")]
    src += f"int main() {{ {LOCALS}\n" + "\n".join(lines) + "\n(void)in, (void)together, (void)common, (void)origin, (void)lane, (void)warp, (void)threadIdx, (void)blockDim, (void)flag, (void)first, (void)second, (void)own, (void)shared, (void)place, (void)peer, (void)mask; }\n"
    (tmp / "reached.cpp").write_text(src); p = subprocess.run([cxx, "-std=c++17", "-O0", "-w", tmp / "reached.cpp", "-o", tmp / "reached"], capture_output=True, text=True)
    if p.returncode: return next((l for l in p.stderr.split("\n") if "error" in l), p.stderr[:300])
    return [int(x) for x in subprocess.run([tmp / "reached"], check=True, capture_output=True, text=True).stdout.split()]


def problems(cxx, rows, cases, tmp):
    got = reached(cxx, rows, cases, tmp)
    if isinstance(got, str): return [f"does not compile: {got}"]
    count = collections.Counter(got); name = lambda i: f"{i} {rows[i][2]}({rows[i][3]})"; numbers = [int(re.match(r"\w+\((\d+)", c)[1]) for c in cases if not c.startswith("#")]
    return [f"missing: {name(i)}" for i in range(len(rows)) if not count[i]] + [f"{c} times: {name(i)}" for i, c in sorted(count.items()) if c > 1] + [f"case {n} calls {name(g)}" for n, g in zip(numbers, got) if n != g]


def main(cxx, source, out):
    rows = [l.split(" | ") for l in source.read_text().splitlines()]; cases = [l for f in ("cases.inc", "clusters.inc") for l in (out / f).read_text().splitlines()]
    at = lambda text: next(i for i, c in enumerate(cases) if text in c)
    half, atom, shuffle = at("__hadd(arg<half, 0>"), at("atomicAdd_block(cell, arg<unsigned int"), at("__shfl_sync(0xffffffffu, arg<unsigned long long, 1>")
    mapped, cta = at("__cluster_map_shared_rank("), at("__isCtaShared(")
    replace = lambda i, c: cases[:i] + c + cases[i + 1:]; other = lambda i, a, b: replace(i, [cases[i].replace(a, b)])
    number = lambda i: re.match(r"\w+\((\d+)", cases[i])[1]
    faults = {"a case left out": (replace(half, []), f"missing: {number(half)} "), "an atomic left out": (replace(atom, []), f"missing: {number(atom)} "),
              "a case there twice": (replace(half, [cases[half]] * 2), f"2 times: {number(half)} "),
              "a duplicate with a number of its own": (replace(half + 1, [re.sub(r"\d+", number(half + 1), cases[half], count=1)]), f"2 times: {number(half)} "),
              "another overload of the same name": (other(half, "arg<half,", "arg<__nv_bfloat16,"), f"missing: {number(half)} "),
              "another overload by one word": (other(shuffle, "arg<unsigned long long, 1>", "arg<unsigned long, 1>"), f"missing: {number(shuffle)} "),
              "a cluster case left out": (replace(mapped, []), f"missing: {number(mapped)} "), "a cluster case there twice": (replace(mapped, [cases[mapped]] * 2), f"2 times: {number(mapped)} "),
              "another function of the same types": (other(cta, "__isCtaShared", "__isClusterShared"), f"missing: {number(cta)} "),
              "a rank of another type": (other(mapped, "peer", "int(peer)"), "does not compile: "), "a pointer of another type": (other(cta, "place", "together"), "does not compile: "),
              "an argument that would convert": (other(at("__ffs(arg<int,"), "arg<int,", "arg<short,"), "does not compile: "),
              "two numbers exchanged": (replace(half, [re.sub(r"\d+", number(half + 1), cases[half], count=1)]), f"case {number(half + 1)} calls {number(half)} ")}
    with tempfile.TemporaryDirectory() as t, concurrent.futures.ThreadPoolExecutor(4) as pool:
        dirs = [pathlib.Path(t) / str(k) for k in range(len(faults) + 1)]; [d.mkdir() for d in dirs]
        found = list(pool.map(lambda x: problems(cxx, rows, x[0], x[1]), zip([cases] + [f[0] for f in faults.values()], dirs)))
    if found[0]: sys.exit("\n".join(found[0][:20]))
    print(f"{len(rows)} declarations, each reached by one case, and that by the case of its number")
    for (what, (_, want)), got in zip(faults.items(), found[1:]):
        if not any(g.startswith(want) for g in got): sys.exit(f"not found: {what}: {got[:3]}")
        print(f"found: {what}: {'; '.join(got[:2])[:150]}")


if __name__ == "__main__": main(sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
