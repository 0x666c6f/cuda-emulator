# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

All 176 spellings of an arrival, of a change of the bytes and of a wait at an mbarrier, also at that of another block, against the words of a GB10 and against cases.py, which counts.
The PTX is translated with tools/inline_ptx.py, which no package has, and built with the headers and the library of the moved package alone. Controls: every wait looks at the other phase and nobody drops out, as on the GB10, and five faults.
Then the 28 spellings with .noComplete that ptxas 13.5 refuses: the translator must too."""
import concurrent.futures, lzma, os, pathlib, resource, runpy, shutil, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[2] / "tools/inline_ptx.py"; COMMON = HERE.parents[1] / "ptx_bulk"; ORDERS = "ascending", "descending", "seeded:3"
cases = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), cases); FORMS, WORDS, CASES = (cases[k] for k in ("FORMS", "WORDS", "CASES"))
FAULTS = {  # in ptx_bulk.h
    "nobody drops out": ("ptx_bulk.h", "return engine::arrive(barrier<S>(word), count, expect, drop); }", "return engine::arrive(barrier<S>(word), count, expect, false); }"),
    "bytes that are there are expected": ("ptx_bulk.h", "bytes, more); }", "bytes, true); }"),
    "a wait with a state looks at the other phase": ("ptx_bulk.h", "state >> 63, sleep", "~state >> 63, sleep"),
    "the own barrier for that of the other block": ("ptx_bulk.h", "return reinterpret_cast<uint64_t*>(place<S>(address, 8)); }", "return S == Space::cluster ? reinterpret_cast<uint64_t*>(::emu::B.sm + 8) : reinterpret_cast<uint64_t*>(place<S>(address, 8)); }"),
    "an arrival takes one byte too few": ("ptx_bulk.h", "(barrier<S>(word), count, expect, drop)", "(barrier<S>(word), count, expect - (expect > 1), drop)"),
}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}"
    wrong = [i for i in range(0, len(want), 4) if got[i:i + 4] != want[i:i + 4]]; names = list(dict.fromkeys(FORMS[i // 4 // WORDS // CASES][0] for i in wrong))
    return f"{len(wrong)} words of {len(names)} spellings unlike, first {names[0]}" if wrong else ""
def no_reporter():
    """One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort."""
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
def words(program, order="ascending"):
    out = program.with_name(f"out-{order}"); p = subprocess.run([program, program.with_name("cases.bin"), out], capture_output=True, timeout=120, preexec_fn=no_reporter, env={**os.environ, "CUDA_EMU_BLOCK_ORDER": order})
    return (out.read_bytes(), "") if not p.returncode else (b"", p.stderr.decode().strip()[-160:])
def program(work, cxx, config, moved, name, wrong=False, fault=None):
    core = moved / "include/cuda-emulator"; out = work / name; out.mkdir()
    if fault:
        core = out / "core"; shutil.copytree(moved / "include/cuda-emulator", core); file, old, new = FAULTS[fault]; text = (core / file).read_text()
        if text.count(old) != 1: sys.exit(f"{fault}: {text.count(old)} times in {file}")
        (core / file).write_text(text.replace(old, new))
    (out / "forms.inc").write_text("#ifdef WAIT\n" + cases["forms"](wrong).replace("constexpr U kForms", "#else\nconstexpr U kForms") + "#endif\n"); (out / "cases.bin").write_bytes(cases["packed"](cases["make"]()))
    flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" else "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off", "-pthread", "-DCUDA_EMU_CORE_TYPES_ONLY", f"-I{core}", f"-I{core}/include", f"-I{COMMON}", f"-I{out}", *(["-DWRONG_PHASE"] if wrong else [])]
    run(*flags, "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "spellings.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", TOOL, out / "raw.ii", "-o", out / "lowered.ii", "--strict")
    run(*flags, "-c", out / "lowered.ii", "-o", out / "main.o"); run(cxx, "-pthread", out / "main.o", next(moved.rglob("libcuda_emulator_sim.a")), "-o", out / "program"); return out / "program"


def refusals():
    """ptxas 13.5: .relaxed, .cluster and .shared::cluster cannot be combined with .noComplete"""
    translate = runpy.run_path(str(TOOL))["translate"]; taken, refused = [], []
    for a in ("arrive", "arrive_drop"):
        for o in cases["orders"]("release"):
            for s in cases["SPACES"]:
                name = f"mbarrier.{a}.noComplete{o}{s}.b64"; there = s.endswith("cluster"); text, out = (f"{name} _, [%0], 1;", "") if there else (f"{name} %0, [%1], 1;", '"=l"(v)')
                try: translate(f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {out} : "{"r" if s else "l"}"(a) : "memory");', True); taken.append(name)
                except Exception: refused.append(name)
    right = [f[0] for f in FORMS if f[1] == "part"]; say(".noComplete", taken == right and len(refused) == 28, f"{len(taken)} spellings taken, {len(refused)} refused")


def main():
    cxx, build, config = sys.argv[1:4]; gb10, control = (lzma.decompress((HERE / f"{n}.xz").read_bytes()) for n in ("gb10", "gb10-wrong-phase")); L = cases["make"](); expected = cases["expected"]; refusals()
    say("cases.py", expected(L) == gb10, unlike(expected(L), gb10) or f"the {len(gb10) // 4:,} words of the GB10, {len(FORMS)} spellings in {len(L):,} blocks"); say("wrong phase on the GB10", expected(L, True) == control, unlike(control, gb10))
    with tempfile.TemporaryDirectory(prefix="inline-ptx-spellings-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        right, wrong = pool.submit(program, work, cxx, config, moved, "right"), pool.submit(program, work, cxx, config, moved, "wrong", True); faults = {n: pool.submit(program, work, cxx, config, moved, f"fault{i}", False, n) for i, n in enumerate(FAULTS)}
        u = [w or unlike(g, gb10) for g, w in (words(right.result(), o) for o in ORDERS)]; say("emulator", not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the blocks"))
        got, why = words(wrong.result()); say("wrong phase", got == control, why or f"{unlike(got, gb10)}, the same as on the GB10: {got == control}")
        for name, f in faults.items(): got, why = words(f.result()); say(f"fault, {name}", got != gb10 and (bool(got) or "cuda_emu: " in why), f"stops: {why}" if why else unlike(got, gb10))
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
