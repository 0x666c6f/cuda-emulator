# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE [deeper]     words of main.cu from a device

Which copies are there after a wait for all but the last 0 to 8 groups, against a rule and the digest of a GB10. The programs have the headers and libraries of the moved package alone; the PTX is translated with tools/inline_ptx.py, which no package has.
Bytes in flight can be old, new or mixed on a device, so they are not compared with it: in the emulator they must be 0xA5. Controls: each wait one group deeper, and faults put into the package."""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[2] / "tools/inline_ptx.py"; FULL = (1 << 64) - 1; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
GROUPS, ROW, LANES, BLOCKS, NONE, FLIES, PENDING = 10, 164, 32, 48, 9, 0xEEEEEEEE, 0xA5A5A5A5; LOOKS = GROUPS + 1; SPELLINGS = "PTX", "__pipeline_wait_prior", "pipeline"


def some(x):
    x &= FULL; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & FULL; x = (x ^ x >> 27) * 0x94D049BB133111EB & FULL
    return x ^ x >> 31


def rule(deeper=False):
    """The words, with FLIES for one in flight, and how many (lane, wait) there are of each depth that leave a copy in flight and have another one there"""
    out, tells = array.array("I"), {}
    for me in range(len(SPELLINGS) * BLOCKS * LANES):
        seed = me + 1; old = [some(seed << 20 | i) & 0xFFFFFFFF for i in range(ROW)]; copies = []
        for k in range(2 * GROUPS):
            r = some(seed * 64 + k); n = 0 if r % 7 == 0 else 4 << (r >> 8) % 3; first = (r >> 16) % (16 // n) * n // 4 if n else 0; source = [some(~(2 * (me * 2 * GROUPS + k) + i)) for i in range(2)]
            words = [source[0] & 0xFFFFFFFF, source[0] >> 32, source[1] & 0xFFFFFFFF, source[1] >> 32]; copies.append([(8 * k + 4 + i, words[i]) for i in range(first, first + n // 4)])
        there = 0
        for g in range(LOOKS):
            issued = min(2 * g + 2, 2 * GROUPS); depth = 0 if g == GROUPS else some(seed * 64 + 48 + g) % 10
            if g + 1 < GROUPS and some(seed * 64 + 32 + g + 1) % 3 == 0: issued += 1
            if g == GROUPS: there = GROUPS
            elif depth != NONE: there = max(there, g + 1 - min(8, depth + deeper))
            row = old[:]; flying = False
            for k in range(issued):
                for i, w in copies[k]: row[i] = w if k < 2 * there else FLIES
                flying |= k >= 2 * there and bool(copies[k])
            out.extend(row)
            if g < GROUPS and depth != NONE and flying and there: tells[SPELLINGS[me // LANES // BLOCKS], depth] = tells.get((SPELLINGS[me // LANES // BLOCKS], depth), 0) + 1
    return out, tells


def unlike(data, want, flies=None):
    """Of a device (flies: None) the words in flight are left out"""
    if len(data) != 4 * len(want): return f"{len(data)} bytes, not {4 * len(want)}"
    got = array.array("I", data); wrong = [i for i in range(len(want)) if got[i] != want[i] and (want[i] != FLIES or flies is not None and got[i] != flies)]
    if not wrong: return ""
    i = wrong[0]; look, word = divmod(i, ROW); lane, g = divmod(look, LOOKS); early = sum(want[i] == FLIES for i in wrong)
    return f"{len(wrong)} words unlike, {early} of them there too early, first {SPELLINGS[lane // LANES // BLOCKS]} lane {lane} behind group {g}, word {word}"


def settled(data, want): return array.array("I", [FLIES if w == FLIES else g for g, w in zip(array.array("I", data), want)]).tobytes()


PIPE, CORE, PTX = "include/cuda_pipeline_primitives.h", "cuda_emu.h", "ptx_inline.h"
FAULTS = {"from 3 on one group more is left": (CORE, "c.group + N < f->group", "c.group + N + (N > 2) < f->group"), "from 3 on one group fewer is left": (CORE, "c.group + N < f->group", "c.group + N < f->group + (N > 2)"),
          "a copy that has no group yet counts as one": (CORE, "c.group + N < f->group", "c.group + N < f->group + (f->copies.back().group == f->group)"),
          "a group without a copy does not count": (CORE, "inline void copies_commit() { B.cur->group++; }", "inline void copies_commit() { B.cur->group += !B.cur->copies.empty() && B.cur->copies.back().group == B.cur->group; }"),
          "__pipeline_wait_prior(5) is 4": (PIPE, "case 5: return emu::copies_wait<5>();", "case 5: return emu::copies_wait<4>();"), "__pipeline_wait_prior(8) is 0": (PIPE, "default: return emu::copies_wait<8>();", "default: return emu::copies_wait<0>();"),
          "wait_group 6 of PTX is 7": (PTX, "copies_wait<int(N)>();", "copies_wait<int(N) + (N == 6)>();"), "pipeline::wait takes its own batch too": ("include/cuda_pipeline.h", "current_batch > batch ? current_batch - batch : 0", "current_batch > batch + 1 ? current_batch - batch - 1 : 0")}


def main():
    want, tells = rule(); deeper, _ = rule(True); gb10 = (HERE / "gb10.txt").read_text().split()[0]; bad = []
    if sys.argv[1] == "judge":
        data = pathlib.Path(sys.argv[2]).read_bytes(); w = deeper if len(sys.argv) > 3 else want; text = unlike(data, w); got = array.array("I", data)
        flying = [i for i in range(len(w)) if w[i] == FLIES]; print(f"{len(w) - len(flying):,} settled words, {len(flying):,} in flight; digest of the settled ones {hashlib.sha256(settled(data, w)).hexdigest()}"); sys.exit(text or None)
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
    flying = sum(w == FLIES for w in want); say("the rule", hashlib.sha256(want.tobytes()).hexdigest() == gb10, f"{len(want) - flying:,} settled words of the GB10, {flying:,} in flight")
    say("each depth", len(tells) == 27 and min(tells.values()) > 50, f"in each of the three spellings, at least {min(tells.values())} waits that leave one copy and have another")
    core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)
    with tempfile.TemporaryDirectory(prefix="async-depths-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
        def program(name, fault=None, *more):
            inside = moved / "include/cuda-emulator"
            if fault:
                file, old, new = fault; shutil.copytree(inside, work / f"include-{name}"); inside = work / f"include-{name}"; text = (inside / file).read_text()
                if text.count(old) != 1: raise SystemExit(f"{name}: {text.count(old)} places for a fault")
                (inside / file).write_text(text.replace(old, new))
            races = ["-DSETTLED", "-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if name == "races" else []
            flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" or fault else "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{inside}", f"-I{inside}/include", *races, *more]
            run(*flags, "-include", "nvcc.h", "-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", HERE / "main.cu", "-o", work / f"{name}.raw.ii"); run(sys.executable, "-IB", TOOL, work / f"{name}.raw.ii", "-o", work / f"{name}.ii", "--strict")
            run(*flags, "-c", work / f"{name}.ii", "-o", work / f"{name}.o"); run(cxx, "-pthread", work / f"{name}.o", "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", work / name); return work / name
        def words(path, order="legacy"):
            p = subprocess.run([path], capture_output=True, timeout=200, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core)); return p.stdout if not p.returncode else p.stderr
        real = {k: pool.submit(program, k) for k in ("plain", "races")}; control = pool.submit(program, "deeper", None, "-DDEEPER"); faults = {n: pool.submit(program, f"fault{i}", f) for i, (n, f) in enumerate(FAULTS.items())}
        for k, p in real.items(): u = [unlike(words(p.result(), o), want, PENDING if k == "plain" else FLIES) for o in ORDERS]; say(k, not any(u), next(filter(None, u), f"the settled words of the GB10, and the others in flight, in {len(ORDERS)} orders of the lanes"))
        data = words(control.result()); u = unlike(data, want, PENDING); say("one group deeper", not unlike(data, deeper, PENDING) and "words unlike" in u, u)
        for n, p in faults.items(): u = unlike(words(p.result()), want, PENDING); say(f"fault, {n}", "words unlike" in u, u or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
