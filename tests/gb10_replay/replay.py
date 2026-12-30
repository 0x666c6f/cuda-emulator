"""python3 -IB replay.py FIXTURE CXX LIBRARY     the emulator gives what a GB10 gave for a kernel that nvcc and CXX both compile, and the faults of the fixture are found
python3 -IB replay.py FIXTURE nvcc OUT         writes what device.cu needs and compiles it to OUT/device. It takes OUT/input.bin, if that is there, and writes its answers to stdout
python3 -IB replay.py source golden OUT GB10   writes golden.txt from the answers of a GB10. The others work out their own words, so there is nothing to write"""
import concurrent.futures, hashlib, json, os, pathlib, re, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; CORE = HERE.parents[1] / "emu"; NAMES = HERE.parent / "nvcc_names" / "declarations.txt"
FLAGS = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init"]
KIND = {  # what to include, the switches, the builds with a fault in the order that `capture.py controls` takes them, and whether there is an input
    "ldg": ("cuda_builtins.h", ["CUDA_EMU_ENABLE_VECTORS"], ["WRONG_THREAD=777", "OMIT=20"], False),
    "cvta": ("cuda_builtins.h", [], ["WRONG_THREAD=20"], False),
    "warp_reduce": ("cuda_builtins.h", ["CUDA_EMU_ENABLE_REDUCE_SYNC"], ["FAULT=OPERAND", "FAULT=MASK", "FAULT=SIGN"], True),
    "warp_match": ("cuda_builtins.h", ["CUDA_EMU_ENABLE_MATCH_SYNC", "CUDA_EMU_LONGLONG_AS_DOUBLE"], ["FAULT=MASK", "FAULT=ANSWER", "FAULT=PREDICATE", "FAULT=OPERAND"], True),
    "source": ("nvcc.h", [], [], False)}
CVTA = "return (uint64_t)(uintptr_t)p; }"
CVTA_FAULTS = ("return (uint64_t)(uintptr_t)p & ~3ull; }", "return (uint64_t)(uintptr_t)p >> 1; }", "return (uint64_t)(uintptr_t)p & 0xFFF; }")


def python(work, *args, ok=True):
    p = subprocess.run([sys.executable, "-IB", *map(str, args)], cwd=work, capture_output=True, text=True)
    if ok and p.returncode: sys.exit(f"{' '.join(map(str, args))}\n{p.stdout[-3000:]}{p.stderr[-3000:]}")
    return p


def prepare(name, work, cxx):
    """the sources with what capture.py writes for them: the input, and the digest of all that decides an answer"""
    shutil.copytree(HERE / name, work, dirs_exist_ok=True)
    if name == "source":
        (work / "out").mkdir(); python(work, "gen.py", NAMES, "out"); print(python(work, "coverage.py", cxx, NAMES, "out").stdout, end=""); python(work, "capture.py", "manifest", "out"); return ["-Iout"]
    python(work, "capture.py", "manifest")
    if (work / "capture.json").read_bytes() != (HERE / name / "capture.json").read_bytes(): sys.exit(f"{name}: capture.json is not that of these sources, which a GB10 ran")
    return []


def digests(work, answers):
    """for each declaration with a result: digest, call, number"""
    code = """import array, hashlib, json, pathlib, re, sys
sys.path.insert(0, "."); import capture
want = json.loads(pathlib.Path("out/capture.json").read_text()); got = capture.read(want, pathlib.Path(sys.argv[1]).read_bytes())
for c in want["cases"]:
    d = c["declaration"]
    if c["columns"]: print(hashlib.sha256(got[c["number"]].tobytes()).hexdigest(), d[re.search(r"\\w+\\(", d).start():], c["number"])"""
    return python(work, "-c", code, answers).stdout


def replay(name, cxx, library, work):
    include, switches, faults, given = KIND[name]; more = prepare(name, work, cxx); jobs = os.cpu_count() or 1

    def build(item):
        exe, flags, core = item
        p = subprocess.run([cxx, *FLAGS, *(f"-D{s}" for s in switches), *flags, *more, "-I", core, "-I", core / "include", "-include", include, "check.cpp", library, "-pthread", "-o", exe], cwd=work, capture_output=True, text=True)
        if p.returncode: sys.exit(f"{name}: {exe} does not compile\n{p.stderr[-3000:]}")

    def run(exe, out, *args, **orders):
        with open(work / out, "wb") as f: subprocess.run([work / exe, *(["input.bin"] if given else []), *args], cwd=work, check=True, stdout=f, timeout=120, env={**os.environ, **orders})
        return (work / out).read_bytes()
    builds = [("O0", ["-O0"], CORE), ("O3", ["-O3"], CORE), *((f"fault{i}", ["-O1", f"-D{f}"], CORE) for i, f in enumerate(faults))]
    if name == "cvta":
        for i, new in enumerate(CVTA_FAULTS):
            core = work / f"core{i}"; shutil.copytree(CORE, core); text = (core / "cuda_emu.h").read_text(); lines = [l for l in text.split("\n") if "__cvta_generic_to_shared" in l and CVTA in l]
            if len(lines) != 1: sys.exit("__cvta_generic_to_shared is not one line")
            (core / "cuda_emu.h").write_text(text.replace(lines[0], lines[0].replace(CVTA, new))); builds.append((f"core_fault{i}", ["-O1"], core))
    with concurrent.futures.ThreadPoolExecutor(min(jobs, 8)) as pool:
        list(pool.map(build, builds)); orders = [{"CUDA_EMU_BLOCK_ORDER": b, "CUDA_EMU_WARP_ORDER": w} for b, w in (("descending", "descending"), ("seeded:7", "seeded:7"), ("ascending", "interleaved:3"))]
        got = list(pool.map(lambda x: run(x[0], f"{x[0]}.bin"), builds)); same = list(pool.map(lambda x: run("O3", f"order{x[0]}.bin", **x[1]), enumerate(orders)))
    if name == "source":
        if got[0] != got[1] or any(s != got[1] for s in same): sys.exit("another answer at -O0 or in another order")
        now, golden = digests(work, "O3.bin").splitlines(), (HERE / name / "golden.txt").read_text().splitlines()
        if [l.split(" ", 1)[1] for l in now] != [l.split(" ", 1)[1] for l in golden]: sys.exit("golden.txt has other declarations than declarations.txt")
        if wrong := [a.split(" ", 1)[1] for a, b in zip(now, golden) if a != b]: sys.exit(f"{len(wrong)} not as on a GB10: {wrong[:20]}")
        print(f"{len(golden)} declarations give the answers of a GB10"); print(python(work, "results.py", "out", "O3.bin").stdout.split("\n")[0]); print(python(work, "capture.py", "faults", "out", "O3.bin").stdout, end=""); return
    if name != "cvta" and (got[0] != got[1] or any(s != got[1] for s in same)): sys.exit("another answer at -O0 or in another order")   # for cvta the file has the addresses of the host too
    files = ["O0.bin", "O3.bin"]
    if name == "cvta": run("O3", "together.bin", "together"); files += ["together.bin"] + [f"order{i}.bin" for i in range(3)]
    for f in files: said = python(work, "capture.py", "verify", f).stdout
    print(said, end=""); print(python(work, "capture.py", "controls", "O3.bin", *(f"fault{i}.bin" for i in range(len(faults)))).stdout, end="")
    if name == "cvta":
        if missed := [i for i in range(3) if not python(work, "capture.py", "verify", f"core_fault{i}.bin", ok=False).returncode]: sys.exit(f"faults of the function not found: {missed}")
        print("3 faults put into __cvta_generic_to_shared are found")


if __name__ == "__main__":
    name, mode, out, *rest = sys.argv[1:]
    if mode == "nvcc":
        work = pathlib.Path(out).resolve(); work.mkdir(parents=True); more = prepare(name, work, "g++"); subprocess.run(["nvcc", "-arch=sm_121", "-std=c++17", "-O3", *more, "device.cu", "-o", "device"], cwd=work, check=True)
    elif mode == "golden": (HERE / name / "golden.txt").write_text(digests(pathlib.Path(out).resolve(), pathlib.Path(rest[0]).resolve()))
    else:
        with tempfile.TemporaryDirectory() as tmp: replay(name, mode, pathlib.Path(out).resolve(), pathlib.Path(tmp))
