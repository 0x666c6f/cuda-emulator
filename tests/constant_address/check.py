# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE [wrong]      words of main.cu from a device

Constant memory and __grid_constant__ parameters by their addresses, against a rule and the digests of a GB10. The marks go through tools/constant_memory.py, which no package has; headers and libraries are those of the moved package.
Controls: main.cu that asks about copies in local memory, as on the GB10, wrong uses that must stop or be refused, and faults put into the package and the tool."""
import array, concurrent.futures, hashlib, os, pathlib, re, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[1] / "tools/constant_memory.py"; THREADS, WORDS = 64, 8; ORDERS = "legacy", "descending", "interleaved:3"
CONSTANT, GRID, GLOBAL, SHARED, LOCAL = 1, 16, 1 << 8, 1 << 12, 1 << 16
# name, bytes, alignment. In the order of main.cu, and for the constants the order in the memory
CONSTANTS = [("one", b"a", 1), ("doubles", struct.pack("<3d", 1.5, -2.25, 1e30), 8), ("odd", bytes(range(1, 16)), 1), ("few", struct.pack("<3h", -1, 300, -5), 2), ("more", struct.pack("<h", 77), 2), ("mixed", struct.pack("<d3h2s", .125, 5, 6, 7, b"xy"), 8),
             ("wide", struct.pack("<8I", *range(1, 9)), 32), ("late", struct.pack("<7H", *range(9, 2, -1)), 2), ("pair", struct.pack("<4i", 31, 32, 33, 34), 4), ("deep", struct.pack("<h", 5), 2)]
MEMORY = "one doubles odd few more late pair wide deep mixed".split()
KERNELS = [[(b"q", 1, 0), (struct.pack("<d3h2s", 3.5, -1, 2, -3, b"mn"), 8, 1), (struct.pack("<h", -9), 2, 0), (bytes([21, 22, 23]), 1, 1), (struct.pack("<6h", 1, 2, 3, 4, 500, 600), 2, 1)], [(bytes(8), 8, 0), (struct.pack("<q", 0x1122334455667788), 8, 1), (struct.pack("<3q", 1 << 40, -7, 8), 8, 1)]]
IN_PTX = "g1 x1 g2 c1 b1 b2 b3 d1 f1 a1 a2 a3 e1 u1 u2 y1 z1 v1".split()  # order.cu


def rule(wrong=False):
    objects, at, place = [], 0, {}
    for name in MEMORY: _, data, align = next(c for c in CONSTANTS if c[0] == name); at = -(-at // align) * align; place[name] = at; at += len(data)
    objects += [(data, place[name], CONSTANT) for name, data, _ in CONSTANTS]
    for parameters in KERNELS:
        at = 0
        for data, align, grid in parameters: at = -(-at // align) * align; objects += [(data, at, GRID | GLOBAL)] * grid; at += len(data)
    out = array.array("I")
    for data, at, flags in objects:
        for t in range(THREADS): i = t % len(data); out.extend([LOCAL, 0, 0, 0, 0, data[i], 0, 0] if wrong else [flags, at + i, 0, at, 1, data[i], data[-1], 1])
    return (out + array.array("I", [LOCAL, LOCAL, SHARED, GLOBAL, GLOBAL, LOCAL] * THREADS)).tobytes()


def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}: {got[-150:]}"
    a, b = array.array("I", got), array.array("I", want); wrong = [i for i in range(len(a)) if a[i] != b[i]]
    return f"{len(wrong)} words unlike, first object {wrong[0] // WORDS // THREADS} word {wrong[0] % WORDS}: {a[wrong[0]]:x} and not {b[wrong[0]]:x}" if wrong else ""


REFUSED = {"in a function": "void f() { static __constant__ int x = 1; }", "in a class": "struct A { static __constant__ int x; };", "a template": "template <class T> __constant__ T x = 1;", "without a name": "__constant__ struct { int a; };",
           "a parameter without a name": "__global__ void k(int, const int __grid_constant__ p) {}", "no parameter": "const int __grid_constant__ x = 1;", "in a template's <>": "template <const int __grid_constant__ N> void f() {}"}
TAKEN = "extern __constant__ int e[]; __constant__ int e[2] = {1, 2}; __constant__ int a = 1, *b, c[2][3] = {{1}}; __constant__ alignas(16) const char t[] = \"; }\"; template <class A, class B> struct Two { A a; B b; }; __constant__ Two<int, char> two[2] = {{1, 2}}; " \
        "extern \"C\" { __constant__ unsigned long long u; } struct { int x; } s; __constant__ decltype(s) d; __global__ void k(const Two<int, char> __grid_constant__ p = Two<int, char>(), int = 3) { char q = '{'; (void)q; }"
SOURCE, HEADER = "tool", "cuda_builtins.h"
FAULTS = {"the namespaces in the order of the source": (SOURCE, "walk(inside, path + [name]); order.append(path + [name])", "order.append(path + [name]); walk(inside, path + [name])"), "all in the order of the source": (SOURCE, "(rank[tuple(self.variables[v][2])], v)", "v"),
          "no alignment of a variable": (SOURCE, "sizeof({name}), __alignof__({name}), {by_place", "sizeof({name}), 1, {by_place"), "no alignment of a parameter": (SOURCE, "__alignof__({name}), {str(grid)", "1, {str(grid)"),
          "every parameter is marked": (SOURCE, "{str(grid).lower()}", "true"), "a marked one is local": (HEADER, "emu::in_local(p) && !emu::in_parameter(p)", "emu::in_local(p)"), "a marked one is not global": (HEADER, "return emu::in_parameter(p) || (", "return ("),
          "constant memory is global": (HEADER, " && !emu::in_constant(p));", ");"), "no constant memory": (HEADER, "return emu::in_constant(p);", "return 0;"), "a number is that of the start": (HEADER, "return emu::from_parameter(rawbits);", "return emu::from_parameter(rawbits & ~size_t(7));")}


def main():
    want, wrong = rule(), rule(True); gb10 = (HERE / "gb10.txt").read_text().split(); digest = lambda d: hashlib.sha256(d).hexdigest(); bad = []
    if sys.argv[1] == "judge": sys.exit(unlike(pathlib.Path(sys.argv[2]).read_bytes(), wrong if len(sys.argv) > 3 else want) or None)
    cxx, build, config = sys.argv[1:4]; core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c, ok=True):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if ok and p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
        return p
    say("the rule", [digest(want), digest(wrong)] == gb10, f"{len(want) // 4:,} words of the GB10, and those of its control")
    with tempfile.TemporaryDirectory(prefix="constant-address-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved); lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
        def program(name, source, *more, fault=None, link=True):
            inside, tool = moved / "include/cuda-emulator", TOOL
            if fault:
                file, old, new = fault; home = work / f"in-{name}"; shutil.copytree(inside, home); inside = home; tool = shutil.copy(TOOL, home / "tool"); text = (home / file).read_text()
                if text.count(old) != 1: raise SystemExit(f"{name}: {text.count(old)} places for a fault")
                (home / file).write_text(text.replace(old, new))
            races = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if name == "races" else []
            flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" or fault else "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{inside}", f"-I{inside}/include", *races, *more]
            run(*flags, "-include", "nvcc.h", "-DCUDA_EMU_MARK_CONSTANTS", "-x", "c++", "-E", "-P", source, "-o", work / f"{name}.raw.ii"); p = run(sys.executable, "-IB", tool, work / f"{name}.raw.ii", "-o", work / f"{name}.ii", ok=False)
            if p.returncode: return p.stderr
            run(*flags, "-c", work / f"{name}.ii", "-o", work / f"{name}.o")
            if link: run(cxx, "-pthread", work / f"{name}.o", "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", work / name)
            return work / name
        def words(path, order="legacy"):
            p = subprocess.run([path], capture_output=True, timeout=200, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core)); return p.stdout if not p.returncode else p.stderr + p.stdout
        def text(name, source, **more): (work / f"{name}.cpp").write_text(source + "\n"); return program(name, work / f"{name}.cpp", **more)
        main_, real = HERE / "main.cu", {}
        for k in ("plain", "races"): real[k] = pool.submit(program, k, main_)
        control, stops, order = pool.submit(program, "control", main_, "-DWRONG_SPACE"), pool.submit(program, "stops", HERE / "stops.cpp"), pool.submit(program, "order", HERE / "order.cu", link=False)
        no = {n: pool.submit(text, f"refused{i}", s) for i, (n, s) in enumerate(REFUSED.items())}; taken = pool.submit(text, "taken", TAKEN, link=False); faults = {n: pool.submit(program, f"fault{i}", main_, fault=f) for i, (n, f) in enumerate(FAULTS.items())}
        for k, p in real.items(): u = [unlike(words(p.result(), o), want) for o in ORDERS]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        say("copies in local memory", words(control.result()) == wrong, "the words of the GB10's control"); told = words(stops.result()).decode(); say("wrong uses", ", 0 not as declared" in told, told.strip()[-300:]); order.result()
        found = sorted((int(m[2]), m[1]) for m in re.finditer(r"addressof\((\w+)\), sizeof\(\w+\), __alignof__\(\w+\), (\d+),", (work / "order.ii").read_text())); say("nested namespaces", [n for _, n in found] == IN_PTX, "the order in nvcc's PTX")
        for n, r in no.items(): e = r.result(); say(f"refused, {n}", isinstance(e, str) and "line " in e, str(e).strip()[-120:])
        taken.result(); n = (work / "taken.ii").read_text().count("static const ::emu::ConstantVariable"); say("other spellings", n == 8, f"{n} variables are marked, and it compiles")
        for n, p in faults.items(): u = unlike(words(p.result()), want); say(f"fault, {n}", bool(u), u[:150] or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
