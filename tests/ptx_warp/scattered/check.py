# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py --judge FILE [--wrong]   compares what a GPU gave with gb10.txt

shfl.sync as inline PTX over scattered lanes, with a segment mask and a bound. cases.py counts the word and the predicate of each lane, and gb10.txt has a SHA-256 for each of the four shuffles of what a GB10 gave.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone. Controls: another segment, as on the GB10, and four faults in the headers."""
import concurrent.futures, hashlib, json, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[2] / "tools/inline_ptx.py"; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
FAULTS = {  # all in ptx_inline.h
    "the bound without the lane's segment": ("const int limit = base | (int(c & 31u) & ~segment);", "const int limit = int(c & 31u) & ~segment;"),
    "past the bound the word of the bound": ("if (!valid) from = lane;", "if (!valid && (mask >> limit & 1u)) from = limit; else if (!valid) from = lane;"),
    "scattered lanes: the predicate always true": ("return {answer, valid};", "return {answer, true};"),
    "scattered lanes: all get the last word that was fetched": ("if (from == j) answer = v;", "answer = v;"),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def of_a_gb10(data):
    """Which of the two records of gb10.txt these bytes are, by the digests of all four"""
    size = len(data) // 4; got = [hashlib.sha256(data[i * size:(i + 1) * size]).hexdigest() for i in range(4)]; lines = [l.split() for l in (HERE / "gb10.txt").read_text().splitlines()]
    return next((k for k in ("right", "wrong_segment") if [d for kind, _, d in lines if kind == k] == got), None)
def unlike(got, want, L):
    """How many lanes of each shuffle, and how many places that nobody writes"""
    if len(got) != len(want): return {"length": len(got)}
    u = {}
    for i in range(0, len(want), 12):
        if got[i:i + 12] != want[i:i + 12]: c = L[i // 384]; k = c[0] if c[1][i // 12 % 32] and got[i + 8:i + 12] == want[i + 8:i + 12] else "guards"; u[k] = u.get(k, 0) + 1
    return u
def text(u): return ", ".join(f"{u[k]} lanes of {k}" for k in sorted(u)) + " unlike" if u else "the words of the GB10"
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
    if not all(f"shfl.sync.{w}.b32" in done for w in cases["WAYS"]): sys.exit(f"not all translated: {done}")
    run(*flags, "-c", out / "lowered.ii", "-o", out / "main.o"); run(cxx, "-pthread", out / "main.o", "-Wl,--start-group", *library, "-Wl,--end-group", "-o", out / "program"); return out / "program"
def faulty(work, cxx, config, moved, n, name): other = work / f"fault{n}"; shutil.copytree(moved, other); plant(other / "include/cuda-emulator", name); return program(work, cxx, config, other, f"faulty{n}")


def main():
    if sys.argv[1] == "--judge": kind = of_a_gb10(pathlib.Path(sys.argv[2]).read_bytes()); print(kind or "not what the GB10 gave"); sys.exit(kind != ("wrong_segment" if "--wrong" in sys.argv else "right"))
    cxx, build, config = sys.argv[1:]; L = cases["make"](); right, wrong = cases["expected"](L), cases["expected"](L, True)
    say("cases.py", of_a_gb10(right) == "right", f"{sum(bool(m) for c in L for m in c[1]):,} lanes that shuffle and {sum(not m for c in L for m in c[1]):,} that do not, the digests of the GB10: {of_a_gb10(right) == 'right'}")
    say("wrong segment on the GB10", of_a_gb10(wrong) == "wrong_segment", text(unlike(wrong, right, L)))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-scattered-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); file = work / "cases.bin"; file.write_bytes(cases["packed"](L)); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        built = {k: pool.submit(program, work, cxx, config, moved, k, *(["-DWRONG_SEGMENT"] if k == "wrong" else [])) for k in ("plain", "races", "wrong")}; faults = {n: pool.submit(faulty, work, cxx, config, moved, i, n) for i, n in enumerate(FAULTS)}
        for k in ("plain", "races"):
            got = [words(built[k].result(), file, o)[0] for o in ORDERS]; u = [unlike(g, right, L) for g in got]; say(k, all(of_a_gb10(g) == "right" for g in got) and not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the lanes")
        got = words(built["wrong"].result(), file)[0]; say("wrong segment", of_a_gb10(got) == "wrong_segment", f"{text(unlike(got, right, L))}, the same as on the GB10: {got == wrong}")
        for name, f in faults.items(): got, why = words(f.result(), file); say(f"fault, {name}", got != right and (bool(got) or "cuda_emu: " in why), text(unlike(got, right, L)) if got else f"stops: {why}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
