# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

Eight mbarriers side by side that all wait for bytes, which come in a drawn order by complete_tx and by bulk copies, against the digest of a GB10 and against cases.py.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the libraries of the moved package alone. Controls: everything at the barrier next to the one that is meant, as on the GB10, and six faults in the scheduler."""
import concurrent.futures, hashlib, os, pathlib, resource, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; SOURCE = HERE.parents[2]; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
BESIDE = """void beside(uint64_t* word, int at, int64_t bytes) {  // when that one waits for bytes too. One byte is always left, as otherwise its phase would have to end here
  const auto f = meetings.find(word + at);
  if (f == meetings.end() || bytes_of(f->second.word) <= 1) return;
  const int64_t now = std::min<int64_t>(std::max<int64_t>(bytes_of(f->second.word) + bytes, 1), 0xFFFFF);
  word[at] = f->second.word = (f->second.word & ~kBytes) | (uint64_t(-now) & 0x1FFFFFull) << 21;
}
"""
PLACE, DONE, LANDS = "/* What PTX asks before an arrival. */\n", "  more_bytes(m, more ? int64_t(bytes) : -int64_t(bytes));\n", "  more_bytes(m, -int64_t(bytes));\n"
FAULTS = {f"{what} count for the barrier {side} too": (old, old + new.format(at)) for side, at in (("above", 1), ("below", -1)) for what, old, new in
          (("bytes that are completed", DONE, "  if (!more) beside(word, {}, -int64_t(bytes));\n"), ("bytes that are expected", DONE, "  if (more) beside(word, {}, int64_t(bytes));\n"), ("bytes that land", LANDS, "  beside(word, {}, -int64_t(bytes));\n"))}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}"
    wrong = [i for i in range(0, len(want), 4) if got[i:i + 4] != want[i:i + 4]]; steps = sum(i // 4 % 34 < 32 for i in wrong)
    return f"what is seen after {steps} of {len(want) // 136 * 32} steps, and {len(wrong) - steps} other words, unlike" if wrong else ""
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, order="legacy"):
    out = program.with_name(f"out-{order}"); p = subprocess.run([program, program.with_name("cases.bin"), out], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order})
    return (out.read_bytes(), "") if not p.returncode else (b"", p.stderr.decode().strip()[-160:])
def program(work, cxx, config, moved, name, fault=None):
    out = work / name; out.mkdir(); core = moved / "include/cuda-emulator"; races = name == "races"; own = []
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", "-DCUDA_EMU_CORE_TYPES_ONLY", f"-I{core}", f"-I{core}/include", f"-I{SOURCE}/tests/ptx_bulk", *(["-DSWAPPED"] if name == "swapped" else [])]
    if fault:  # a scheduler of its own, in front of that of the library
        t = (SOURCE / "emu/cuda_emu.cpp").read_text()
        for old, new in ((PLACE, BESIDE + PLACE), FAULTS[fault]):
            if t.count(old) != 1: sys.exit(f"{fault}: {t.count(old)} times in cuda_emu.cpp")
            t = t.replace(old, new)
        (out / "cuda_emu.cpp").write_text(t); run(*flags, f"-I{SOURCE}/emu", "-c", out / "cuda_emu.cpp", "-o", out / "cuda_emu.o"); own = [out / "cuda_emu.o"]
    (out / "cases.bin").write_bytes(cases["packed"](cases["make"]())); more = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []
    run(*flags, *more, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "beside.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", SOURCE / "tools/inline_ptx.py", out / "raw.ii", "-o", out / "low.ii", "--strict"); run(*flags, *more, "-c", out / "low.ii", "-o", out / "main.o")
    run(cxx, "-pthread", out / "main.o", *own, "-Wl,--start-group", *(next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in (("races", "sim") if races else ("sim",))), "-Wl,--end-group", "-o", out / "program"); return out / "program"


def main():
    cxx, build, config = sys.argv[1:4]; L = cases["make"](); right, swapped = cases["expected"](L), cases["expected"](L, True); golden = dict(x.split() for x in (HERE / "gb10.txt").read_text().splitlines() if x[0] != "#")
    for n, w in (("right", right), ("swapped", swapped)): say(f"cases.py, {n}", hashlib.sha256(w).hexdigest() == golden[n], f"the digest of the GB10 is that of {len(w) // 4:,} words, {len(L)} blocks" if hashlib.sha256(w).hexdigest() == golden[n] else "not the digest of the GB10")
    with tempfile.TemporaryDirectory(prefix="inline-ptx-beside-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = {k: pool.submit(program, work, cxx, config, moved, k) for k in ("plain", "races", "swapped")}; faults = {n: pool.submit(program, work, cxx, config, moved, f"fault{i}", n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"): u = [w or unlike(g, right) for g, w in (words(built[k].result(), o) for o in ORDERS)]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        got, why = words(built["swapped"].result()); say("everything at the barrier beside", got == swapped, f"{why or unlike(got, right)}, the same as on the GB10: {got == swapped}")
        for n, f in faults.items(): got, why = words(f.result()); say(f"fault, {n}", got != right and (bool(got) or "cuda_emu: " in why), f"stops: {why}" if why else unlike(got, right))
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
