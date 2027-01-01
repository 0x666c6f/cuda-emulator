# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE [wrong]      words of main.cu from a device

In which memory an address is that another lane handed over, against a rule and the digests of a GB10.
Controls: the lanes' own objects in shared memory, as on the GB10, wrong uses that must stop, and faults put into the emulator."""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, signal, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; TOOL = HERE.parents[1] / "tools/constant_memory.py"
THREADS, AWAY, ORDERS = 96, (0, 1, 31, 32, 63, 95), ("legacy", "descending", "seeded:7", "interleaved:3")
GLOBAL, SHARED, LOCAL, GRID = 1, 1 << 4, 1 << 8, 1 << 16
KINDS = [("local", 40, LOCAL), ("a __shared__ variable", 96, SHARED), ("the launch memory", 256, SHARED), ("global", 96, GLOBAL), ("a plain parameter", 14, LOCAL), ("a __grid_constant__ parameter", 14, GRID | GLOBAL)]
STOPS = {"global": "in shared or local memory", "hint": "cuda_emu: ", "local": "outside the local memory of this lane"}
NOT_GLOBAL = "  if (own_local(p)) return true;\n"
FAULTS = {"only the lane's own is local": (NOT_GLOBAL, "  return own_local(p);\n"), "the first stack alone": ("p) - behind[-1] < kStack", "p) - stacks[0] < kStack"), "the stack behind it": ("behind != stacks.begin() && uintptr_t(p) - behind[-1]", "behind != stacks.end() && *behind - uintptr_t(p)"),
          "a parameter is only its lane's": ("if (p && in_local(p) && !own_local(p))", "if (false)"), "all that is not shared is local": (NOT_GLOBAL, "  return !in_block(p);\n")}


def rule(wrong=False):
    out = array.array("I")
    for t in range(THREADS):
        for away in AWAY:
            for kind, (_, size, flags) in enumerate(KINDS):
                at = (t + away) % THREADS % size; flags = SHARED if wrong and not kind else flags
                out.extend([flags, at | size - at << 16, at if flags & (SHARED | GRID) else 0])
    for t in range(THREADS): out.extend([t % 40, 1, t * 3 + t % 40 & 255])
    return out.tobytes()


def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}: {got[-150:]}"
    a, b = array.array("I", got), array.array("I", want); wrong = [i for i in range(len(a)) if a[i] != b[i]]
    if not wrong: return ""
    i = wrong[0]; where = f"{KINDS[i // 3 % 6][0]}, {AWAY[i // 18 % 6]} lanes away, word {i % 3}" if i < THREADS * 108 else "the lane's own"
    return f"{len(wrong)} words unlike, first {where}: {a[i]:x} and not {b[i]:x}"


def main():
    want, wrong = rule(), rule(True); gb10 = (HERE / "gb10.txt").read_text().split(); digest = lambda d: hashlib.sha256(d).hexdigest(); bad = []
    if sys.argv[1] == "judge": sys.exit(unlike(pathlib.Path(sys.argv[2]).read_bytes(), wrong if len(sys.argv) > 3 else want) or None)
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
    say("the rule", [digest(want), digest(wrong)] == gb10, f"{len(want) // 4:,} words of the GB10, and those of its control")
    with tempfile.TemporaryDirectory(prefix="address-lanes-") as folder, concurrent.futures.ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        inside = moved / "include/cuda-emulator"; lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}; (work / "room.cpp").write_text("alignas(128) thread_local unsigned char of_the_launch[8192];\n")
        flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
        def program(name, source, *more, races=False, first=()):
            check = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []; use = [*flags, f"-I{inside}", f"-I{inside}/include", *check, *more]
            run(*use, "-include", "nvcc.h", "-DCUDA_EMU_MARK_CONSTANTS", "-x", "c++", "-E", "-P", HERE / source, "-o", work / f"{name}.raw.ii"); run(sys.executable, "-IB", TOOL, work / f"{name}.raw.ii", "-o", work / f"{name}.ii")
            run(*use, "-c", work / f"{name}.ii", "-o", work / f"{name}.o"); run(*flags, work / f"{name}.o", work / "room.cpp", *first, "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", work / name); return work / name
        def faulty(number, old, new):  # its own copy of the scheduler, in front of the one in the library
            core = work / f"in{number}"; shutil.copytree(EMU, core); text = (core / "cuda_emu.cpp").read_text()
            if text.count(old) != 1: raise SystemExit(f"{text.count(old)} places for a fault: {old}")
            (core / "cuda_emu.cpp").write_text(text.replace(old, new)); run(*flags, "-O0", f"-I{core}", f"-I{core}/include", "-c", core / "cuda_emu.cpp", "-o", work / f"in{number}.o"); return program(f"fault{number}", "main.cu", first=[work / f"in{number}.o"])
        def words(path, *args, order="legacy"):
            p = subprocess.run([path, *args], capture_output=True, timeout=200, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.returncode, p.stdout, p.stderr
        real = {"plain": pool.submit(program, "plain", "main.cu"), "races": pool.submit(program, "races", "main.cu", races=True)}; control = pool.submit(program, "control", "main.cu", "-DWRONG_SPACE"); stops = pool.submit(program, "stops", "stops.cpp"); faults = {n: pool.submit(faulty, i, *f) for i, (n, f) in enumerate(FAULTS.items())}
        for k, p in real.items(): u = [unlike(b"".join(words(p.result(), order=o)[1:]), want) for o in ORDERS]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        say("the lanes' objects in shared memory", words(control.result())[1] == wrong, "the words of the GB10's control")
        for n, text in STOPS.items(): end, out, err = words(stops.result(), n); say(f"another lane's variable, {n}", end == -signal.SIGABRT and not out and text in err.decode(), err.decode().strip()[-150:])
        say("the lane's own variable", words(stops.result(), "control") == (0, b"ends\n", b""), "ends")
        for n, p in faults.items(): u = unlike(b"".join(words(p.result())[1:]), want); say(f"fault, {n}", bool(u), u[:150] or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
