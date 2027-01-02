# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py BUILD CONFIG           BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py --faults COMPILER LIBRARY   two faults in the scheduler, which must be noticed

Scattered groups of a warp at different votes at the same time, against the words of a GB10 and against cases.py, which counts lane by lane. The control is a wrong mask, as on the GB10."""
import concurrent.futures, lzma, os, pathlib, resource, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases)
RUN, READY = "    f[i]->fn(lanes);\n    B.cur = nullptr;", "    bool there = (mask & ~open) == 0;"
FAULTS = {
    "each group gets the vote of the first one": (RUN, RUN.replace("f[i]->fn", "f[__builtin_ctz(open)]->fn")),
    "a group waits until all others are at the same vote": (READY, READY + "\n    for (uint32_t j = 0; j < 32; ++j) there = there && (!(open >> j & 1u) || f[j]->fn == f[i]->fn);"),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want, lanes):
    """How many answers of each vote, and how many words that nobody writes"""
    if len(got) != len(want): return {"length": len(got)}
    u = {}
    for i, (a, b) in enumerate(zip(struct.iter_unpack("<I", got), struct.iter_unpack("<I", want))):
        if a != b: mask, ops, *_ = lanes[i // 5]; k = cases["OPS"][ops[i % 5]] if mask and i % 5 < 3 and ops[i % 5] < 4 else "alone" if mask and i % 5 == 3 else "guard"; u[k] = u.get(k, 0) + 1
    return u
def text(u): return ", ".join(f"{u[k]} of {k}" for k in sorted(u)) + " unlike" if u else "the words of the GB10"
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, file, order="legacy"):
    p = subprocess.run([program, file], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}); return p.stdout, p.stderr.decode().strip()[-160:]
def package(work, build, config):
    run("cmake", "--install", build, "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
    own = work / "project"; own.mkdir(); [shutil.copy(HERE / f, own) for f in ("CMakeLists.txt", "kernel.cu", "main.cpp")]
    run("cmake", "-S", own, "-B", own / "out", f"-DCMAKE_BUILD_TYPE={config}", f"-DCMAKE_PREFIX_PATH={moved}"); run("cmake", "--build", own / "out", "--parallel", 3)
    if str(moved) not in (own / "out/CMakeCache.txt").read_text(): sys.exit("the project took another package")
    return own / "out"
def faulty(work, cxx, library, name):
    """The program with a scheduler of its own, in front of that of the library"""
    old, new = FAULTS[name]; t = (EMU / "cuda_emu.cpp").read_text(); folder = work / str(list(FAULTS).index(name)); folder.mkdir()
    if t.count(old) != 1: sys.exit(f"{name}: not in cuda_emu.cpp")
    (folder / "cuda_emu.cpp").write_text(t.replace(old, new)); out = folder / "program"
    run(cxx, "-std=c++17", "-O1", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{EMU}", f"-I{EMU}/include", folder / "cuda_emu.cpp", "-include", "nvcc.h", HERE / "main.cpp", library, "-o", out); return out


def main():
    gb10, wrong = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", "gb10-wrong-mask")); lanes = cases["make"](); expected = cases["expected"]
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(2) as pool:
        work = pathlib.Path(folder); file = work / "cases.bin"; file.write_bytes(cases["packed"](lanes))
        if sys.argv[1] == "--faults":
            for name, program in zip(FAULTS, pool.map(lambda n: faulty(work, *sys.argv[2:4], n), FAULTS)): got, why = words(program, file); say(f"fault, {name}", got != gb10 and (bool(got) or "made no progress" in why), text(unlike(got, gb10, lanes)) if got else f"stops: {why}")
        else:
            say("cases.py", expected(lanes) == gb10, text(unlike(expected(lanes), gb10, lanes))); say("wrong mask on the GB10", expected(lanes, True) == wrong and wrong != gb10, text(unlike(wrong, gb10, lanes))); out = package(work, pathlib.Path(sys.argv[1]).resolve(), sys.argv[2])
            for k in ("plain", "races"): u = [unlike(words(out / k, file, o)[0], gb10, lanes) for o in ORDERS]; say(k, not any(u), f"{text(next(filter(None, u), {}))}, in {len(ORDERS)} orders of the lanes")
            got = words(out / "wrong_mask", file)[0]; say("wrong mask", got == wrong, f"{text(unlike(got, gb10, lanes))}, the same as on the GB10: {got == wrong}")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
