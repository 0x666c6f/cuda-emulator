# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

bar.red.popc as inline PTX, 40 times in a row at one place with no other barrier between them, in blocks of 32 to 1,024 threads: against the words of a GB10, and against cases.py, which counts who says yes.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone. Controls: the count of the turn before, as on the GB10, and three faults in the headers."""
import concurrent.futures, json, lzma, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[2] / "tools/inline_ptx.py"; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
FAULTS = {  # all in ptx_inline.h
    "each arrival publishes what there is so far": ("  state.pending += predicate;", "  state.pending += predicate;\n  state.result = state.pending;"),
    "the count goes on from the turn before": ("    state.pending = state.arrived = 0;", "    state.arrived = 0;"),
    "a thread reads before it waits": ("  block_sync(&state);\n  return state.result;", "  const uint32_t early = state.result;\n  block_sync(&state);\n  return early;"),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want, L):
    """How many counts of each size of a block, and how many places that nobody writes"""
    if len(got) != len(want): return {"length": len(got)}
    u, at = {}, 0
    for (n, _), turns in L.items():
        for i in range(at, at + 8 * n * len(turns), 8):
            if got[i:i + 8] != want[i:i + 8]: k = f"{n:4} threads" if got[i + 4:i + 8] == want[i + 4:i + 8] else "guards"; u[k] = u.get(k, 0) + 1
        at += 8 * n * len(turns)
    return u
def text(u): return ", ".join(f"{u[k]} with {k.strip()}" for k in sorted(u)) + " unlike" if u else "the words of the GB10"
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, file, order="legacy"): p = subprocess.run([program, file], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}); return p.stdout, p.stderr.decode().strip()[-140:]
def plant(core, name):
    old, new = FAULTS[name]; t = (core / "ptx_inline.h").read_text()
    if t.count(old) != 1: sys.exit(f"{name}: not in ptx_inline.h")
    (core / "ptx_inline.h").write_text(t.replace(old, new))
def program(work, cxx, config, moved, name, *more):
    core = moved / "include/cuda-emulator"; library = [next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in (("races", "sim") if name == "races" else ("sim",))]; out = work / name; out.mkdir()
    races = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"] if name == "races" else []
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O3", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", f"-I{core}", f"-I{core}/include", *races, *more]
    run(*flags, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "kernel.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", TOOL, out / "raw.ii", "-o", out / "lowered.ii", "--report", out / "report.json", "--strict")
    done = json.loads((out / "report.json").read_text())["lowered"]
    if done.get("bar.red.popc.u32") != 2 or done.get("barrier.cta.red.popc.aligned.u32") != 1: sys.exit(f"not all translated: {done}")
    run(*flags, "-c", out / "lowered.ii", "-o", out / "main.o"); run(cxx, "-pthread", out / "main.o", "-Wl,--start-group", *library, "-Wl,--end-group", "-o", out / "program"); return out / "program"
def faulty(work, cxx, config, moved, n, name): other = work / f"fault{n}"; shutil.copytree(moved, other); plant(other / "include/cuda-emulator", name); return program(work, cxx, config, other, f"faulty{n}")


def main():
    cxx, build, config = sys.argv[1:]; gb10, stale = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", "gb10-stale")); L = cases["make"](); expected = cases["expected"]
    say("cases.py", expected(L) == gb10, f"{text(unlike(expected(L), gb10, L))}, {sum(n * len(t) for (n, _), t in L.items()):,} counts in {sum(map(len, L.values())):,} turns")
    say("stale count on the GB10", expected(L, True) == stale and stale != gb10, text(unlike(stale, gb10, L)))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-repeated-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); file = work / "cases.bin"; file.write_bytes(cases["packed"](L)); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = {k: pool.submit(program, work, cxx, config, moved, k, *(["-DSTALE"] if k == "stale" else [])) for k in ("plain", "races", "stale")}; faults = {n: pool.submit(faulty, work, cxx, config, moved, i, n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"): u = [unlike(words(built[k].result(), file, o)[0], gb10, L) for o in ORDERS]; say(k, not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the warps")
        got = words(built["stale"].result(), file)[0]; say("stale count", got == stale, f"{text(unlike(got, gb10, L))}, the same as on the GB10: {got == stale}")
        for name, f in faults.items(): got, why = words(f.result(), file); say(f"fault, {name}", got != gb10 and (bool(got) or "cuda_emu: " in why), text(unlike(got, gb10, L)) if got else f"stops: {why}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
