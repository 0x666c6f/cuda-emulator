# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py judge FILE        the words of main.cpp, from a GB10 too, against the rule and gb10.txt
python3 -IB check.py run CXX LIBRARY   the emulator, the types it must not take, and faults put into emu/atomics.h"""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; FULL = (1 << 64) - 1
KINDS, FUNCTIONS, CASES, WORDS, THREADS = ["Plain", "NoDefault", "OwnAddress", "uint4", "__int128", "__u128Atomic"], 6, 6, 8, 128
FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", "-include", "nvcc.h"]
COMPARE = "(old[0] == want[0] && old[1] == want[1])"
TURN = "std::swap({0}[0], {0}[1]);"
FAULTS = {"the halves of the result exchanged": ("  memcpy(result, old, 16);", "  " + TURN.format("old") + " memcpy(result, old, 16);"),
          "the halves of the new value exchanged": ("  memcpy(next, value, 16);", "  memcpy(next, value, 16); " + TURN.format("next")),
          "the halves of the compare exchanged": ("memcpy(want, compare, 16);", "{ memcpy(want, compare, 16); " + TURN.format("want") + " }"),
          "only the low half compared": (COMPARE, "(old[0] == want[0])"), "only the high half compared": (COMPARE, "(old[1] == want[1])"),
          "a compare that is unlike stores too": ("writes ? next : nullptr", "next"), "nothing stored": ("writes ? next : nullptr", "nullptr"),
          "the result is the new value": ("  memcpy(result, old, 16);", "  memcpy(result, writes ? next : old, 16);")}


def some(x):
    x &= FULL; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & FULL; x = (x ^ x >> 27) * 0x94D049BB133111EB & FULL
    return (x ^ x >> 31) | 1


def rule():
    out = array.array("Q")
    for i in range(len(KINDS) * 2 * FUNCTIONS * CASES * THREADS):
        seed, c, f = i + 1, i // THREADS % CASES, i // THREADS // CASES % FUNCTIONS; old = some(seed * 8), some(seed * 8 + 1)
        out.extend([*old, *((some(seed * 8 + 6), some(seed * 8 + 7)) if f > 2 or c == 0 else old), 0, 0, 0, 0])
    total = (41 << 64 | FULL - 99) + 4 * THREADS; out.extend([total & FULL, total >> 64]); return out


def judge(data, want=rule()):
    got = array.array("Q")
    if len(data) != 8 * len(want): return f"{len(data)} bytes, not {8 * len(want)}"
    got.frombytes(data); wrong = [i for i in range(len(want)) if got[i] != want[i]]
    if wrong:
        i = wrong[0]; n = i // WORDS // THREADS
        return f"{len(wrong)} words, first " + ("the count" if i >= len(want) - 2 else f"{KINDS[n // CASES // FUNCTIONS // 2]} function {n // CASES % FUNCTIONS} case {n % CASES} word {i % WORDS}")
    return "" if hashlib.sha256(data).hexdigest() == (HERE / "gb10.txt").read_text().split()[0] else "not the digest of the GB10"


def run(cxx, library):
    core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0); bad = []
    def compiled(out, *more, emu=EMU):
        return subprocess.run([cxx, *FLAGS, *more, f"-I{emu}", f"-I{emu}/include", *(["-fsyntax-only", "-x", "c++", HERE / "kernel.cu"] if out is None else [HERE / "main.cpp", library, "-o", out])], capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def words(name, *more, emu=EMU):
            p = compiled(work / name, *more, emu=emu)
            if p.returncode: return "does not compile: " + p.stderr[-1500:]
            p = subprocess.run([work / name], capture_output=True, timeout=120, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core))
            return judge(p.stdout) if not p.returncode else p.stderr.decode()[-300:]
        def fault(i, old, new):
            emu = work / f"emu{i}"; shutil.copytree(EMU, emu); text = (emu / "atomics.h").read_text()
            if text.count(old) != 1: return f"does not compile: {text.count(old)} places"
            (emu / "atomics.h").write_text(text.replace(old, new)); return words(f"fault{i}", "-O1", emu=emu)
        real = [pool.submit(words, f"r{i}", *f) for i, f in enumerate((["-O0"], ["-O3"], ["-O1", "-std=c++20"]))]; off = pool.submit(compiled, None, "-D__NV_DISABLE_128_ATOMICS")
        found = {n: pool.submit(fault, i, *f) for i, (n, f) in enumerate(FAULTS.items())}
        bad += [r.result() for r in real if r.result()]; bad += [off.result().stderr[-1500:]] if off.result().returncode else []
        for n, r in found.items():
            print(f"{n}: {r.result()[:120]}")
            if "words, first" not in r.result(): bad.append(f"not noticed: {n}: {r.result()}")
    if bad: sys.exit("\n".join(bad))
    print(f"{len(rule())} words as on a GB10, at -O0 and -O3 and in C++20; {len(FAULTS)} faults are found")


if __name__ == "__main__":
    if sys.argv[1] == "judge": sys.exit(judge(pathlib.Path(sys.argv[2]).read_bytes()) or None)
    run(*sys.argv[2:])
