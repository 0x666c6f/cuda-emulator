# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG [votes]   BUILD: a build of the emulator, which is installed to a place of its own and moved

bar.red.popc as inline PTX, 40 times in a row at one place with no other barrier between them, in blocks of 32 to 1,024 threads: against the words of a GB10, and against cases.py, which counts who says yes.
With `votes` the same for bar.red.and and bar.red.or, in votes/, with answers that are true and false in turn.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone. Controls: the count of the turn before, or for the votes the other operator, as on the GB10, and faults in the headers and in the translator."""
import concurrent.futures, json, lzma, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
VOTES = sys.argv[4:] == ["votes"]; HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[2] / "tools/inline_ptx.py"; HERE = HERE / "votes" if VOTES else HERE; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
CONTROL, RECORD, MACRO = ("wrong operator", "gb10-wrong-operator", "-DWRONG_OPERATOR") if VOTES else ("stale count", "gb10-stale", "-DSTALE")
PTX = {"bar.red.and.pred": 2, "barrier.cta.red.and.aligned.pred": 1, "bar.red.or.pred": 2} if VOTES else {"bar.red.popc.u32": 2, "barrier.cta.red.popc.aligned.u32": 1}  # what the translator must have found
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
FAULTS = {  # in ptx_inline.h, or for the votes in the translator too
    "each arrival publishes what there is so far": ("ptx_inline.h", "  state.pending += predicate;", "  state.pending += predicate;\n  state.result = state.pending;"),
    "the count goes on from the turn before": ("ptx_inline.h", "    state.pending = state.arrived = 0;", "    state.arrived = 0;"),
    "a thread reads before it waits": ("ptx_inline.h", "  block_sync(&state);\n  return state.result;", "  const uint32_t early = state.result;\n  block_sync(&state);\n  return early;"),
}
if VOTES: FAULTS.update({
    "and: one false is let through": ("inline_ptx.py", "' == ::emu::B.dims.x' if mode == 'and'", "' >= ::emu::B.dims.x - 1' if mode == 'and'"),
    "or: asks for two": ("inline_ptx.py", "if mode == 'and' else ' != 0'", "if mode == 'and' else ' > 1'"),
})
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want, L):
    """How many answers of each size of a block, and how many places that nobody writes"""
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
def plant(core, tool, name):
    file, old, new = FAULTS[name]; path = tool if file == tool.name else core / file; t = path.read_text()
    if t.count(old) != 1: sys.exit(f"{name}: not in {file}")
    path.write_text(t.replace(old, new))
def program(work, cxx, config, moved, name, *more, tool=TOOL):
    core = moved / "include/cuda-emulator"; library = [next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in (("races", "sim") if name == "races" else ("sim",))]; out = work / name; out.mkdir()
    races = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"] if name == "races" else []
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O3", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", f"-I{core}", f"-I{core}/include", *races, *more]
    run(*flags, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "kernel.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", tool, out / "raw.ii", "-o", out / "lowered.ii", "--report", out / "report.json", "--strict")
    done = json.loads((out / "report.json").read_text())["lowered"]
    if MACRO not in more and any(done.get(k) != n for k, n in PTX.items()): sys.exit(f"not all translated: {done}")
    run(*flags, "-c", out / "lowered.ii", "-o", out / "main.o"); run(cxx, "-pthread", out / "main.o", "-Wl,--start-group", *library, "-Wl,--end-group", "-o", out / "program"); return out / "program"
def faulty(work, cxx, config, moved, n, name): other = work / f"fault{n}"; shutil.copytree(moved, other); tools = work / f"tools{n}"; shutil.copytree(TOOL.parent, tools); plant(other / "include/cuda-emulator", tools / TOOL.name, name); return program(work, cxx, config, other, f"faulty{n}", tool=tools / TOOL.name)


def main():
    cxx, build, config = sys.argv[1:4]; gb10, control = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", RECORD)); L = cases["make"](); expected = cases["expected"]
    say("cases.py", expected(L) == gb10, f"{text(unlike(expected(L), gb10, L))}, {sum(n * len(t) for (n, _), t in L.items()):,} answers in {sum(map(len, L.values())):,} turns")
    say(f"{CONTROL} on the GB10", expected(L, True) == control and control != gb10, text(unlike(control, gb10, L)))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-repeated-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); file = work / "cases.bin"; file.write_bytes(cases["packed"](L)); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = {k: pool.submit(program, work, cxx, config, moved, k, *([MACRO] if k == "control" else [])) for k in ("plain", "races", "control")}; faults = {n: pool.submit(faulty, work, cxx, config, moved, i, n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"): u = [unlike(words(built[k].result(), file, o)[0], gb10, L) for o in ORDERS]; say(k, not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the warps")
        got = words(built["control"].result(), file)[0]; say(CONTROL, got == control, f"{text(unlike(got, gb10, L))}, the same as on the GB10: {got == control}")
        for name, f in faults.items(): got, why = words(f.result(), file); say(f"fault, {name}", got != gb10 and (bool(got) or "cuda_emu: " in why), text(unlike(got, gb10, L)) if got else f"stops: {why}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
