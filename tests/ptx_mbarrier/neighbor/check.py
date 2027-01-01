# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

An mbarrier that is made invalid and set up again with another count between two that are in use, and one between words of data, against the words of a GB10 and against cases.py.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the libraries of the moved package alone. Controls: a neighbor that forgets its arrivals, as on the GB10, and four faults in the scheduler."""
import concurrent.futures, lzma, os, pathlib, resource, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; SOURCE = HERE.parents[2]; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
INIT, AGAIN, INVAL = "void mbarrier_init(uint64_t* word, uint32_t count, uint32_t layout) {\n", "  meetings[word] = {*word = field << 43 | field << 1 | layout};\n", "  meetings.erase(word);\n}\nnamespace {\nuint64_t arrive_at"
NEAR = """thread_local std::map<uint64_t*, uint32_t> gone;  // made invalid, in which block
void near(uint64_t* word, void (*change)(Meeting&)) {
  for (uint64_t* n : {word - 1, word + 1}) {
    const auto f = meetings.find(n);
    if (f != meetings.end()) change(f->second), *n = f->second.word;
  }
}
"""
FAULTS = {"the neighbor forgets its arrivals": "near(word, [](Meeting& m) { m.word = (m.word & ~kMissing) | (m.word >> 1 & 0xFFFFFull) << 43; });", "the neighbor is in the other phase": "near(word, [](Meeting& m) { m.word ^= kPhase; });",
          "the neighbor forgets its bytes": "near(word, [](Meeting& m) { m.word &= ~kBytes; });", "16 bytes are written": "if (!meetings.count(word + 1)) word[1] = 0;"}
NAMES = "guards", "waits before", "lower: missing", "lower: before its bytes", "lower: end", "upper: missing", "upper: before its bytes", "upper: end", "between: missing", "between: end", "alone: missing", "alone: end"
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}"
    u = {}
    for i, (a, b) in enumerate(zip(memoryview(got).cast("I"), memoryview(want).cast("I"))):
        if a != b: u[NAMES[i % 12]] = u.get(NAMES[i % 12], 0) + 1
    return ", ".join(f"{n} of '{k}'" for k, n in u.items()) + " unlike" if u else ""
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, order="legacy"):
    out = program.with_name(f"out-{order}"); p = subprocess.run([program, program.with_name("cases.bin"), out], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order})
    return (out.read_bytes(), "") if not p.returncode else (b"", p.stderr.decode().strip()[-160:])
def program(work, cxx, config, moved, name, fault=None):
    out = work / name; out.mkdir(); core = moved / "include/cuda-emulator"; races = name == "races"; own = []
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", "-DCUDA_EMU_CORE_TYPES_ONLY", f"-I{core}", f"-I{core}/include", f"-I{SOURCE}/tests/ptx_bulk", *(["-DFORGETS"] if name == "forgets" else [])]
    if fault:  # a scheduler of its own, in front of that of the library
        t = (SOURCE / "emu/cuda_emu.cpp").read_text()
        for old, new in ((INIT, NEAR + INIT), (INVAL, "  gone[word] = B.idx.x + 1u;\n" + INVAL), (AGAIN, AGAIN + f"  if (gone.count(word) && gone[word] == B.idx.x + 1u) {{ {FAULTS[fault]} }}\n")):
            if t.count(old) != 1: sys.exit(f"{fault}: {t.count(old)} times in cuda_emu.cpp")
            t = t.replace(old, new)
        (out / "cuda_emu.cpp").write_text(t); run(*flags, f"-I{SOURCE}/emu", "-c", out / "cuda_emu.cpp", "-o", out / "cuda_emu.o"); own = [out / "cuda_emu.o"]
    (out / "cases.bin").write_bytes(cases["packed"](cases["make"]())); more = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []
    run(*flags, *more, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "neighbor.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", SOURCE / "tools/inline_ptx.py", out / "raw.ii", "-o", out / "low.ii", "--strict"); run(*flags, *more, "-c", out / "low.ii", "-o", out / "main.o")
    run(cxx, "-pthread", out / "main.o", *own, "-Wl,--start-group", *(next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in (("races", "sim") if races else ("sim",))), "-Wl,--end-group", "-o", out / "program"); return out / "program"


def main():
    cxx, build, config = sys.argv[1:4]; gb10, forgets = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", "gb10-forgets")); L = cases["make"](); expected = cases["expected"]
    say("cases.py", expected(L) == gb10, unlike(expected(L), gb10) or f"the {len(gb10) // 4:,} words of the GB10, {len(L)} blocks, {cases['ROUNDS']} rounds"); say("a neighbor that forgets, on the GB10", expected(L, True) == forgets, unlike(forgets, gb10))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-neighbor-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = {k: pool.submit(program, work, cxx, config, moved, k) for k in ("plain", "races", "forgets")}; faults = {n: pool.submit(program, work, cxx, config, moved, f"fault{i}", n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"): u = [w or unlike(g, gb10) for g, w in (words(built[k].result(), o) for o in ORDERS)]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        got, why = words(built["forgets"].result()); say("a neighbor that forgets", got == forgets, f"{why or unlike(got, gb10)}, the same as on the GB10: {got == forgets}")
        for n, f in faults.items(): got, why = words(f.result()); say(f"fault, {n}", got != gb10 and (bool(got) or "cuda_emu: " in why), f"stops: {why}" if why else unlike(got, gb10))
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
