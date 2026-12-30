"""python3 -IB check.py names CXX            what source sees that has no header but CUDA's own, behind `-include nvcc.h`
python3 -IB check.py values CXX LIBRARY   kernel.cu gives what a GB10 gave (golden.txt)
python3 -IB check.py golden ANSWERS       writes golden.txt from the output of device.cu
python3 -IB check.py write CXX CENSUS     writes declarations.txt from the signatures.json of a census of CUDA's headers
The first two need no toolkit."""
import collections, concurrent.futures, hashlib, json, os, pathlib, re, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-fsyntax-only", "-w", "-fmax-errors=0", "-ffp-contract=off", "-fno-strict-aliasing"]
OWN = ("cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h", "cuda_fp6.h", "cuda_fp4.h")  # a file includes these itself, and all others come with nvcc


def absent(cxx, declared, tmp, first=("-include", "nvcc.h"), core=CORE):
    """(absent, inconclusive, errors). Absent: the headers compile and the declaration is not there with its exact types. Inconclusive: a header itself is wrong, so nothing is known of any declaration behind it,
    also if g++ says so at the end of the file, behind all probes. These are neither there nor absent. The address of a function converts to no other type, and a macro is called and gives the type that it should."""
    lines, groups = {}, collections.defaultdict(list)
    for d in declared: groups[d[0] if d[0] in OWN else ""].append(d)

    def group(item):
        header, here = item
        f = tmp / f"{header or 'none'}.cpp"; top = f'#include "{header}"\n' if header else "\n"
        text = "".join(f"namespace n{i} {{ using R = {r}; R (*const p)({a}) = &::{n}; }}\n" if kind == "function" else
                       f"namespace n{i} {{ using R = {r}; template <class T> T v(); struct S {{ static void f() {{ decltype(auto) r = {n}({', '.join(f'v<{t.strip()}>()' for t in a.split(',') if t.strip())}); static_assert(__is_same(decltype(r), R)); }} }}; }}\n"
                       if r != "void" else f"namespace n{i} {{ void f() {{ {n}({', '.join(f'({t.strip()}){{}}' for t in a.split(',') if t.strip())}); }} }}\n"
                       for i, (_, r, n, a, kind) in enumerate(here))
        f.write_text(top + text + "int control = nothing_has_this_name;\n")
        p = subprocess.run([cxx, *FLAGS, "-I", core, "-I", core / "include", *first, f], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        out, last = set(), None
        for line in p.stderr.split("\n"):  # an error inside a header belongs to the line of this file that was named last, before it or behind it
            if m := re.match(rf"{re.escape(str(f))}:(\d+):\d+:\s+(?:(?:fatal )?(error)|required from here|  in|note)", line):
                last = int(m[1])
                if m[2]: out.add(last)
            elif re.search(r":\s+required from here", line): last = None  # asked for by a header itself and by no line of this file
            elif re.search(r"error: static assertion failed", line) and last: out.add(last)
            elif re.search(r"(?:fatal )?error: ", line) and not re.match(re.escape(str(f)), line): out.add(("elsewhere", line))
        if len(here) + 2 not in out: sys.exit(f"{header}: a name that nothing has was not refused\n{p.stderr[:1500]}")
        wrong = {here[i - 2] for i in out if isinstance(i, int) and 2 <= i < len(here) + 2}; other = [o for o in out if not isinstance(o, int) or o < 2]
        return (set(), set(here), other) if other else (wrong, set(), [])
    with concurrent.futures.ThreadPoolExecutor(4) as pool: parts = list(pool.map(group, groups.items()))
    return set().union(*(p[0] for p in parts)), set().union(*(p[1] for p in parts)), [o for p in parts for o in p[2]]


def listed(name): return [tuple(l.split(" | ")) for l in (HERE / name).read_text().splitlines()]
def declared(): return listed("declarations.txt") + listed("elsewhere.txt")  # the second: those whose answers other tests hold to a GB10


def write(cxx, census, tmp):
    """All declarations of a census of CUDA's headers that are there: a function if one has these types, else a macro that takes and gives them."""
    rows = [(h, " ".join(r.split()), n, " ".join(a.split())) for n, _, h, r, a, _ in json.loads(pathlib.Path(census).read_text())]
    TYPES = {"__CLZ_RETURN_TYPE": "unsigned int", "__CLZ_PARAMETER_TYPE": "unsigned int", "__CLZLL_PARAMETER_TYPE": "unsigned long"}  # macros of CUDA's, on Arm with GCC 11.4 or later
    rows = [(h, TYPES.get(r, r), n, TYPES.get(a, a)) for h, r, n, a in rows]
    host = [(*r, "function") for r in rows if r[0] not in OWN]; not_host, _, o = absent(cxx, host, tmp, first=("-include", "cmath"))  # __sinf and others of the C library, which are not CUDA's
    if o: sys.exit(f"INCONCLUSIVE, nothing written: {o[:3]}")
    rows = [r for r in rows if r[0] in OWN or (*r, "function") in not_host]; keep, other = [], []
    for kind in ("function", "macro"):
        wrong, _, o = absent(cxx, [(*r, kind) for r in rows], tmp); other += o
        keep += [(*r, kind) for r in rows if (*r, kind) not in wrong]; rows = [r for r in rows if (*r, kind) in wrong]
    if other: sys.exit(f"INCONCLUSIVE, nothing written: {other[:3]}")
    (HERE / "declarations.txt").write_text("".join(" | ".join(r) + "\n" for r in sorted(set(keep) - set(listed("elsewhere.txt"))))); print(f"{len(keep)} declarations there, {len(rows)} not")


def compiles(cxx, tmp, core=CORE, first=("-include", "nvcc.h"), more=""):
    f = tmp / "more.cpp"; f.write_text(f'#include "{HERE / "check.cpp"}"\n{more}\n')
    return subprocess.run([cxx, *FLAGS, "-I", core, "-I", core / "include", *first, f], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True).returncode == 0


def verify(cxx, tmp):
    rows = declared(); wrong, unknown, other = absent(cxx, rows, tmp)
    print(f"{len(rows) - len(wrong) - len(unknown)} declarations there, {len(wrong)} absent, {len(unknown)} INCONCLUSIVE")
    if wrong or unknown: sys.exit(f"not there with nvcc.h: {sorted(wrong)[:5]}; not known, as a header is wrong: {other[:3]}")
    if not compiles(cxx, tmp): sys.exit("kernel.cu does not compile as it is")
    print(f"{len(rows)} declarations of {len({r[2] for r in rows})} names are there, each with its exact types")
    # a wrong type is noticed in every group: here the result is another one
    for header in (*OWN, "crt/device_functions.h"):
        some = [r for r in rows if r[0] == header and r[4] == "function"][:20]; bad, _, _ = absent(cxx, [(h, "struct nobody *", n, a, k) for h, _, n, a, k in some], tmp)
        if len(bad) != len(some): sys.exit(f"{header}: a wrong type was not noticed")
    # behind a header that is wrong every declaration is inconclusive, and none is there or absent: one that is there, one that nothing has, and one with other types
    some = [("", "int", "__popc", "unsigned int", "function"), ("", "int", "nothing_has_this_name_either", "int", "function"), ("", "struct nobody *", "__popc", "unsigned int", "function")]
    late = "template <class T> int late(T) { static_assert(sizeof(T) == 8); return 0; }\ninline int uses_late() { return late(1); }\n"  # g++ reports it at the end of the file
    BROKEN = {"at the top": "static_assert(sizeof(int) == 8);\n", "in a template that the header instantiates": "template <class T> struct needs { static_assert(sizeof(T) == 8); };\ntemplate struct needs<int>;\n", "at the end of the file": late, "in the syntax": "int broken( {;\n"}
    if (a := absent(cxx, some, tmp)) != (set(some[1:]), set(), []): sys.exit(f"behind whole headers: {a}")
    for what, text in BROKEN.items():
        tree = tmp / "broken"; shutil.copytree(CORE, tree); f = tree / "nvcc.h"; f.write_text(f.read_text() + text); a = absent(cxx, some, tmp, core=tree); shutil.rmtree(tree)
        if a[:2] != (set(), set(some)): sys.exit(f"a header wrong {what} was not inconclusive: {a}")
    print(f"{len(BROKEN)} kinds of broken header: {len(BROKEN) * len(some)} of {len(BROKEN) * len(some)} probes INCONCLUSIVE, none there and none absent")
    # a name of a header that the file does not include is not there, and a value of the file itself can have it
    if not compiles(cxx, tmp, more="#ifdef CUDA_EMU_CUDA_FP8_H\n#error\n#endif") or compiles(cxx, tmp, first=()): sys.exit("a header is there that the file does not include, or kernel.cu needs no nvcc.h")
    f = tmp / "own.cpp"; f.write_text("struct half { int mine; };\nint hsqrt(int x) { return x; }\n")
    if subprocess.run([cxx, *FLAGS, "-I", CORE, "-I", CORE / "include", "-include", "nvcc.h", f]).returncode: sys.exit("the FP16 names are there without cuda_fp16.h")
    # every line of nvcc.h does something: without it a declaration or kernel.cu is lost
    text = (CORE / "nvcc.h").read_text(); lines = [l for l in text.split("\n") if re.match(r"#(define CUDA_EMU_(?!NVCC$|SHUFFLES)|include|define __CUDACC__$)|CUDA_EMU_SHUFFLES", l)]
    lines.remove('#include "fast_math.h"')  # glibc declares the same names, so without it kernel.cu compiles and does not link: nvcc_kernel has their values
    trees = []
    for i, line in enumerate(lines):
        if text.count(line + "\n") != 1: sys.exit(f"{line} is not there once")
        tree = tmp / f"without{i}"; shutil.copytree(CORE, tree); (tree / "nvcc.h").write_text(text.replace(line + "\n", "\n")); trees.append((line, tree))

    def noticed(item):
        line, tree = item; work = pathlib.Path(tempfile.mkdtemp(dir=tmp))
        if not compiles(cxx, work, tree): return line, False
        lost, unknown, _ = absent(cxx, rows, work, core=tree); return line if lost else None, bool(unknown)
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool: seen = list(pool.map(noticed, trees))
    found = [f for f, _ in seen if f]
    if n := sum(u for _, u in seen): print(f"{n} of {len(lines)} lines INCONCLUSIVE for some headers: not counted as a loss")
    if unneeded := sorted(set(lines) - set(found)): sys.exit(f"nothing notices that these are gone: {unneeded}")
    print(f"each of {len(lines)} lines of nvcc.h is needed")


def values(cxx, library, tmp):
    """kernel.cu gives what it gave on a GB10, and faults in the header are found."""
    golden = [l.split(" ", 1) for l in (HERE / "golden.txt").read_text().splitlines()]; want = {n: d for d, n in golden}

    def run(core, name, *more):
        exe = tmp / name
        subprocess.run([cxx, *[f for f in FLAGS if f not in ("-fsyntax-only", "-w")], "-O1", "-Wall", "-Wextra", "-Werror", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", *more, "-I", core, "-I", core / "include", "-include", "nvcc.h", HERE / "check.cpp", library, "-pthread", "-o", exe], check=True)
        got = digests(subprocess.run([exe], check=True, capture_output=True, timeout=60).stdout)
        if list(got) != [n for _, n in golden]: sys.exit(f"other names than in golden.txt: {set(got) ^ set(want)}")
        return {n for n in got if got[n] != want[n]}
    if wrong := run(CORE, "check"): sys.exit(f"not as on a GB10: {sorted(wrong)}")
    print(f"{len(golden)} results of kernel.cu for {THREADS} threads are those of a GB10")
    if wrong := run(CORE, "classes", "-DCUDA_EMU_ENABLE_HALF_CLASSES"): sys.exit(f"not as on a GB10 with the classes of FP16 and BF16: {sorted(wrong)}")
    for first, *switch in (("nvcc.h",), ("cuda_builtins.h", "-DCUDA_EMU_SHFL_DOWN_SYNC")):   # the four types that __shfl_down_sync takes from cuda_fp16.h and cuda_bf16.h
        subprocess.run([cxx, *(f for f in FLAGS if f != "-w"), "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-DCUDA_EMU_ENABLE_HALF_CLASSES", *switch, "-I", CORE, "-I", CORE / "include", "-include", first, "-x", "c++", HERE / "pairs.cu"], check=True)
    # those two pairs are let through by name: any other class that is not trivially copyable is refused, with the classes and without
    own = "struct T { int x; T() {} T(const T& o) : x(o.x + 1) {} %s};\nT f(T v) { return __shfl_down_sync(0xffffffffu, v, 1); }\n"
    for more in ("", "using cuda_emu_pair = int; "):
        for on in ([], ["-DCUDA_EMU_ENABLE_HALF_CLASSES"]):
            p = subprocess.run([cxx, *FLAGS, "-DCUDA_EMU_SHFL_DOWN_SYNC", *on, "-I", CORE, "-I", CORE / "include", "-include", "cuda_builtins.h", "-x", "c++", "-"], input=own % more, env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
            if p.returncode == 0 or "__shfl_down_sync does not take this type" not in p.stderr: sys.exit(f"a caller's class with a copy constructor was not refused {on}")
    print("the same with the classes of FP16 and BF16")
    word = "words[k] = warp_op(shuffle_part_warp<WAY>, in, 4).out[0];"
    faults = {"the second word of 64 bits stays": ("cuda_emu.h", word, "if (k == 0) " + word, "__shfl_xor_sync(double)"),
              "an up shuffle is a down shuffle": ("nvcc.h", "emu::shuffle<1>(mask, v, delta, uint32_t(width))", "emu::shuffle_down(mask, v, delta, width)", "__shfl_up_sync(half2)"),
              "the lane is off by one": ("nvcc.h", "emu::shuffle_index(mask, v, uint32_t(lane), ", "emu::shuffle_index(mask, v, uint32_t(lane ^ 1), ", "__shfl_sync(int)")}

    def seeded(item):
        i, (file, old, new, name) = item; text = (CORE / file).read_text()
        if text.count(old) != 1: sys.exit(f"{old} is not there once")
        tree = tmp / f"fault{i}"; shutil.copytree(CORE, tree); (tree / file).write_text(text.replace(old, new)); return name in run(tree, f"seeded{i}")
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool: found = list(pool.map(seeded, enumerate(faults.values())))
    if not all(found): sys.exit(f"faults not found: {[f for f, ok in zip(faults, found) if not ok]}")
    print(f"{len(faults)} seeded faults are found")


THREADS = 4096


def digests(out):
    """name, a zero, 8 bytes for each thread; and so on"""
    got, i = {}, 0
    while i < len(out):
        j = out.index(b"\0", i); block = out[j + 1:j + 1 + 8 * THREADS]
        if len(block) != 8 * THREADS: sys.exit("the output is cut")
        got[out[i:j].decode()] = hashlib.sha256(block).hexdigest(); i = j + 1 + 8 * THREADS
    return got


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "golden": (HERE / "golden.txt").write_text("".join(f"{d} {n}\n" for n, d in digests(pathlib.Path(args[0]).read_bytes()).items())); sys.exit()
    with tempfile.TemporaryDirectory() as work: {"names": verify, "values": values, "write": write}[mode](*args, pathlib.Path(work))
