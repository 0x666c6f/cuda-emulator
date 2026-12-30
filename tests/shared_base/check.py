# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py judge CASE FILE          the words of one launch against the rule and against the digest of what a GB10 gave
python3 -IB check.py digests FOLDER           the digests of FOLDER/right.0 to right.5, which come from a GB10
python3 -IB check.py replay CXX LIBRARY [SOURCE...]  the emulator gives the same, wrong uses stop, and with the sources of the library: faults in it are found"""
import array, concurrent.futures, hashlib, json, os, pathlib, resource, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"
SHAPES = [(1, 64, 0), (6, 96, 0), (5, 256, 0), (1, 64, 1), (6, 96, 1), (6, 96, 0)]; COLUMNS = ["high", "start", "same", "own", "narrow", "order"]


def rule(case):
    blocks, threads, variable = SHAPES[case]; out = array.array("I")
    for b in range(blocks):
        for t in range(threads):
            launch = (t * 7 + b * 31 + 1) & 255
            if case == 5: out.extend([0, (b % 2 << 24) + 1024, ((b ^ 1) % 2 << 24) + 1024, launch, (t * 7 + (b ^ 1) * 31 + 1) & 255, 1])
            elif variable and t < 32: byte = (t * 5 + b * 29 + 3) & 255; out.extend([0, 1024, 1, byte, byte, 1])
            else: out.extend([0, 1024 + 80 * variable, 1, launch, launch, 1])
    return out


def judge(case, data):
    """what is wrong, for each column how many words"""
    want = rule(case); got = array.array("I")
    if len(data) != 4 * len(want): return [f"{len(data)} bytes, not {4 * len(want)}"]
    got.frombytes(data); wrong = [f"{name} {n} of {len(want) // 6}" for i, name in enumerate(COLUMNS) if (n := sum(a != b for a, b in zip(got[i::6], want[i::6])))]
    if not wrong and hashlib.sha256(data).hexdigest() != json.loads((HERE / "gb10.json").read_text())[str(case)]: wrong.append("digest of the GB10")
    return wrong


FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", "-include", "nvcc.h"]
STOPS = ["outside the shared memory of this block", "outside the shared memory of this block", "did not give to emu::shared_variable", "outside the shared memory of this block", "is no place in the shared memory", "is no place in the shared memory",
         "is no place in the shared memory", "is no place in the shared memory", "a number of shared memory", "is no place in the shared memory", "more variables than", "outside the launch's shared memory", "inside a kernel", "with another size", "no __shared__ variable", "outside the shared memory of this block", ""]
# One fault each in emu/cuda_emu.cpp, and the launches of main.cpp that must show it. `more` is more.cpp.
FAULTS = {"one off": ("shared_start() + s.offset;", "shared_start() + s.offset + 1;", {0, 1, 2, 3, 4, 5, "more"}), "the host's address": ("bool device_shared() { return numbers.on; }", "bool device_shared() { return false; }", {0, 1, 2, 3, 4, 5, "more"}),
          "another base for each block": ("return kDynamic + numbers.variables;", "return kDynamic + numbers.variables + 16 * B.idx.x;", {1, 2, 4, 5, "more"}),
          "no window for a rank": ("if (!s.window) return uint64_t(s.rank) * kBlock", "if (!s.window) return uint64_t(0) * kBlock", {5, "more"}),
          "the launch memory not behind the variables": ("return kDynamic + numbers.variables;", "return kDynamic;", {3, 4, "more"}),
          "variables without alignment": ("+ align - 1) & ~(align - 1);", ");", {"more"}), "back to the own block": ("return address({rank, 0, at - start}, rank);", "return B.sm + (at - start);", {"more"}),
          "a switch that stays with the first thread": ("    numbers = how;\n", "", {1, 2, 4, 5, "more"})}


def replay(cxx, library, sources):
    def run(*cmd, **k): return subprocess.run([str(c) for c in cmd], capture_output=True, **k)
    def must(p):
        if p.returncode: sys.exit(p.stderr.decode()[-3000:])
    core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)  # one byte: no dump, and the crash reporter of the system stays away
    def start(exe, *args): return run(exe, *args, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core), timeout=60)
    def words(exe, case):
        p = start(exe, case); return judge(case, p.stdout) if not p.returncode else ["stopped: " + p.stderr.decode().strip()[-200:]]
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def build(job):
            out, flags, what, emu = job; must(run(cxx, *flags, *FLAGS, f"-I{emu}", f"-I{emu}/include", HERE / what, library, "-o", work / out))
        builds = [(f"{n}_{o}", [f"-{o}", *d], f, EMU) for o in ("O0", "O3") for n, f, d in (("main", "main.cpp", []), ("plain", "main.cpp", ["-DPLAIN"]), ("wrong", "main.cpp", ["-DWRONG_SPACE"]), ("more", "more.cpp", []))]
        list(pool.map(build, builds)); bad = []
        for o in ("O0", "O3"):
            results = {(n, c): pool.submit(words, work / f"{n}_{o}", c) for n in ("main", "plain", "wrong") for c in range(6)}
            for (n, c), r in results.items():
                r = r.result()
                # Without the switch the numbers are the host's, and the control takes shared memory for global memory
                if n == "main" and r or n == "plain" and not r or n == "wrong" and not any("__cvta_generic_to_global of an address in shared" in x for x in r): bad.append((o, n, c, r))
            p = start(work / f"more_{o}")
            if p.returncode or p.stdout != b"exact\n": bad.append((o, "more", p.stderr.decode()[-300:]))
            for i, (p, text) in enumerate(zip(pool.map(lambda i: start(work / f"more_{o}", i), range(len(STOPS))), STOPS)):
                if (p.returncode == 0) != (text == "") or text not in p.stderr.decode(): bad.append((o, "wrong use", i, p.returncode, p.stderr.decode()[-300:]))
        if bad: sys.exit("\n".join(map(str, bad)))
        print(f"6 launches as on a GB10, {len(STOPS) - 1} wrong uses and the wrong memory stop, at -O0 and -O3")
        if not sources: return
        # The faults. Only cuda_emu.cpp is another one, the rest is built once.
        text = (EMU / "cuda_emu.cpp").read_text(); flags = ["-O1", *FLAGS[:-2], f"-I{EMU}", f"-I{EMU}/include", "-c"]; todo = [(s, work / f"{pathlib.Path(s).stem}.o") for s in sources if not s.endswith("cuda_emu.cpp")]
        rest = [o for _, o in todo]
        for i, (name, (old, new, _)) in enumerate(FAULTS.items()):
            if text.count(old) != 1: sys.exit(f"{name}: {text.count(old)} places")
            (work / f"fault{i}.cpp").write_text(text.replace(old, new)); todo.append((work / f"fault{i}.cpp", work / f"fault{i}.o"))
        todo += [(HERE / "main.cpp", work / "m.o"), (HERE / "more.cpp", work / "n.o")]
        for p in pool.map(lambda j: run(cxx, *flags, *(["-include", "nvcc.h"] if j[1].stem in "mn" else []), j[0], "-o", j[1]), todo): must(p)
        def fault(i):
            for x in "mn": must(run(cxx, "-pthread", work / f"{x}.o", work / f"fault{i}.o", *rest, "-o", work / f"{x}{i}"))
            p = start(work / f"n{i}"); return {c for c in range(6) if words(work / f"m{i}", c)} | ({"more"} if p.returncode else set())
        missed = [f"{n}: {got} and not {want[2]}" for (n, want), got in zip(FAULTS.items(), pool.map(fault, range(len(FAULTS)))) if got != want[2]]
        if missed: sys.exit("\n".join(map(str, missed)))
        print(f"{len(FAULTS)} faults in the emulator are found")


if __name__ == "__main__":
    if sys.argv[1] == "judge": sys.exit("; ".join(judge(int(sys.argv[2]), pathlib.Path(sys.argv[3]).read_bytes())) or None)
    elif sys.argv[1] == "digests": print(json.dumps({str(c): hashlib.sha256((pathlib.Path(sys.argv[2]) / f"right.{c}").read_bytes()).hexdigest() for c in range(6)}, indent=1))
    else: replay(sys.argv[2], sys.argv[3], sys.argv[4:])
