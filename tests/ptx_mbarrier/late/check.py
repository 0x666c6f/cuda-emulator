# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

A thread that waits by the state of its arrival only when the others have already arrived in the next phase, for the 30 spellings of test_wait and try_wait by state, against the words of a GB10 and against cases.py.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone. Controls: the old state where the new one is due, as on the GB10, and two faults."""
import concurrent.futures, lzma, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; SOURCE = HERE.parents[2]; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
OLD = "inline bool wait_state(A word, uint64_t state, bool sleep) { return mbarrier_wait(barrier<Space::cta>(word), state >> 63, sleep); }"
HEAD = "inline bool wait_state(A word, uint64_t state, bool sleep) { const uint64_t w = *barrier<Space::cta>(word); const bool begun = (w >> 43 & 0xFFFFFu) != (w >> 1 & 0xFFFFFu); "
FAULTS = {"an ended phase is forgotten when the next one has arrivals": HEAD + "return mbarrier_wait(barrier<Space::cta>(word), state >> 63, sleep) && !begun; }",
          "any arrival of the next phase ends it for a state": HEAD + "return mbarrier_wait(barrier<Space::cta>(word), state >> 63, sleep) || (begun && !sleep); }"}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c, **k):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True, **k)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}"
    names = ("the end seen", "own old state", "late", "count", "too early", "old state again", "guard", "guard"); u = {}
    for i, (a, b) in enumerate(zip(memoryview(got).cast("I"), memoryview(want).cast("I"))):
        if a != b: u[names[i % 8]] = u.get(names[i % 8], 0) + 1
    return ", ".join(f"{n} of {k}" for k, n in u.items()) + " unlike" if u else ""
def no_reporter(): resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, order="legacy"):
    out = program.with_name(f"out-{order}"); p = subprocess.run([program, program.with_name("cases.bin"), out], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order})
    return (out.read_bytes(), "") if not p.returncode else (b"", p.stderr.decode().strip()[-160:])
def package(work, build, config):
    run("cmake", "--install", build, "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved); return moved
def program(work, cxx, config, moved, name, *more, fault=None):
    out = work / name; out.mkdir(); core = moved / "include/cuda-emulator"
    if fault:
        core = out / "core"; shutil.copytree(moved / "include/cuda-emulator", core); t = (core / "ptx_bulk.h").read_text()
        if t.count(OLD) != 1: sys.exit("no wait_state in ptx_bulk.h")
        (core / "ptx_bulk.h").write_text(t.replace(OLD, FAULTS[fault]))
    (out / "forms.inc").write_text(cases["forms"]()); (out / "cases.bin").write_bytes(cases["packed"](cases["make"]())); races = name == "races"
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", "-DCUDA_EMU_CORE_TYPES_ONLY", f"-I{core}", f"-I{core}/include", f"-I{SOURCE}/tests/ptx_bulk", f"-I{out}", *more,
             *(["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else [])]
    run(*flags, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "late.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", SOURCE / "tools/inline_ptx.py", out / "raw.ii", "-o", out / "low.ii", "--strict"); run(*flags, "-c", out / "low.ii", "-o", out / "main.o")
    run(cxx, "-pthread", out / "main.o", "-Wl,--start-group", *(next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in (("races", "sim") if races else ("sim",))), "-Wl,--end-group", "-o", out / "program"); return out / "program"


def main():
    cxx, build, config = sys.argv[1:4]; gb10, stale = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", "gb10-stale")); L = cases["make"](); expected = cases["expected"]
    say("rule", expected(L) == gb10, unlike(expected(L), gb10) or f"the {len(gb10) // 4:,} words of the GB10, {len(cases['FORMS'])} spellings, {len(L)} blocks, {cases['PHASES']} phases"); say("stale state on the GB10", expected(L, True) == stale, unlike(stale, gb10))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-late-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); moved = package(work, pathlib.Path(build).resolve(), config); built = {k: pool.submit(program, work, cxx, config, moved, k, *(["-DSTALE"] if k == "stale" else [])) for k in ("plain", "races", "stale")}
        faults = {n: pool.submit(program, work, cxx, config, moved, f"fault{i}", fault=n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"): u = [w or unlike(g, gb10) for g, w in (words(built[k].result(), o) for o in ORDERS)]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        got, why = words(built["stale"].result()); say("stale state", got == stale, f"{why or unlike(got, gb10)}, the same as on the GB10: {got == stale}")
        for n, f in faults.items(): got, why = words(f.result()); say(f"fault, {n}", got != gb10, f"stops: {why}" if why else unlike(got, gb10))
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
