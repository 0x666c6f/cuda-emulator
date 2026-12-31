# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE [deeper]     words of main.cu from a device

Runs of empty cp.async groups before a wait, against a rule and the digest of a GB10. Bytes in flight can be old, new or mixed on a device, so they are not compared with it: in the emulator they must be 0xA5."""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[1] / "tools/inline_ptx.py"
RUN, LANES, CASES, ROW, FLIES, PENDING = 8, 64, 576, 28, 0xEEEEEEEE, 0xA5A5A5A5; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
GB10 = "09e534ad1dea5889e568fcc36b074b9b47f501ce8fab5bd7f338ce594b7a8674"  # of the settled words, with FLIES for each one in flight. CUDA 13.5, sm_121
CORE, OLD = "cuda_emu.h", "inline void copies_commit() { B.cur->group++; }"
def commits(rule): return CORE, OLD, "inline void copies_commit() { Fiber* f = B.cur; static thread_local uint32_t run[1024]; uint32_t& r = run[f->tid.x]; const bool empty = f->copies.empty() || f->copies.back().group != f->group; r = empty ? r + 1 : 0; " + rule + " }"
FAULTS = {"no empty group counts": commits("f->group += !r;"), "the second in a row does not count": commits("f->group += r < 2;"), "the third in a row does not count": commits("f->group += r < 3;"), "the seventh in a row does not count": commits("f->group += r < 7;"), "an empty group counts twice": commits("f->group += r ? 2 : 1;"),
          "a copy without a group counts as one": (CORE, "c.group + N < f->group", "c.group + N < f->group + (f->copies.back().group == f->group)")}


def rule(deeper=False, all_there=False):
    out = array.array("I"); rows = []
    for me in range(CASES):
        between, behind, depth = me % RUN, me // RUN % RUN, me // RUN ** 2; depth = min(8, depth + deeper)
        old = [0xC0000000 + (me << 8) + i for i in range(ROW)]; new = [(12 * me + i + 1) * 0x9E3779B1 & 0xFFFFFFFF for i in range(12)]; now, end = old[:], old[:]
        for copy, there in enumerate((depth <= between + behind + 1, depth <= behind, False)): now[8 * copy + 4:8 * copy + 8] = new[4 * copy:4 * copy + 4] if there else [FLIES] * 4; end[8 * copy + 4:8 * copy + 8] = new[4 * copy:4 * copy + 4]
        rows.append((end if all_there else now, end))
    for _ in range(2):
        for me in range(CASES): other = me // LANES * LANES + (me + 33) % LANES; out.extend(rows[me][0] + rows[other][0] + rows[other][1])
    return out


def unlike(data, want, flies=None):
    """Of a device (flies: None) the words in flight are left out"""
    if len(data) != 4 * len(want): return f"{len(data)} bytes, not {4 * len(want)}: {data[-150:]}"
    got = array.array("I", data); wrong = [i for i in range(len(want)) if got[i] != want[i] and (want[i] != FLIES or flies is not None and got[i] != flies)]
    if not wrong: return ""
    case, word = divmod(wrong[0], 3 * ROW); me = case % CASES
    return f"{len(wrong)} words unlike, first with {me % RUN} empty groups between, {me // RUN % RUN} behind and a wait for all but {me // RUN ** 2}, look {word // ROW} word {word % ROW}"


def settled(data, want): return array.array("I", [FLIES if w == FLIES else g for g, w in zip(array.array("I", data), want)]).tobytes()


def main():
    want, deeper = rule(), rule(True); bad = []
    if sys.argv[1] == "judge": w = deeper if len(sys.argv) > 3 else want; data = pathlib.Path(sys.argv[2]).read_bytes(); print(hashlib.sha256(settled(data, w)).hexdigest(), sum(x == FLIES for x in w), "words in flight, there already:", sum(x == FLIES and g == e for x, g, e in zip(w, array.array("I", data), rule(all_there=True)))); sys.exit(unlike(data, w) or None)
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
    say("the rule", hashlib.sha256(want.tobytes()).hexdigest() == GB10, f"{sum(w != FLIES for w in want):,} settled words of the GB10, {sum(w == FLIES for w in want):,} in flight")
    with tempfile.TemporaryDirectory(prefix="empty-groups-") as folder, concurrent.futures.ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved); lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
        def program(number, *more, races=False, fault=None):
            inside, out = moved / "include/cuda-emulator", work / f"p{number}"; out.mkdir()
            if fault:
                file, old, new = fault; shutil.copytree(inside, out / "in"); inside = out / "in"; text = (inside / file).read_text()
                if text.count(old) != 1: raise SystemExit(f"{text.count(old)} places for a fault: {old}")
                (inside / file).write_text(text.replace(old, new))
            check = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else []
            flags = [cxx, "-std=c++17", "-w", "-O0" if config == "Debug" or fault else "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{inside}", f"-I{inside}/include", *check, *more]
            run(*flags, "-include", "nvcc.h", "-DCUDA_EMULATOR_TRANSLATE_PTX", "-x", "c++", "-E", "-P", HERE / "main.cu", "-o", out / "raw.ii"); run(sys.executable, "-IB", TOOL, out / "raw.ii", "-o", out / "main.ii", "--strict")
            run(*flags, "-c", out / "main.ii", "-o", out / "main.o"); run(cxx, "-pthread", out / "main.o", "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", out / "program"); return out / "program"
        def words(path, order="legacy"): p = subprocess.run([path], capture_output=True, timeout=200, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.stdout + p.stderr
        plain, races, control = pool.submit(program, 0), pool.submit(program, 1, "-DSETTLED", races=True), pool.submit(program, 2, "-DDEEPER"); faults = {n: pool.submit(program, 3 + i, fault=f) for i, (n, f) in enumerate(FAULTS.items())}
        for name, p, flies in (("without the race check", plain, PENDING), ("with it", races, FLIES)): u = [unlike(words(p.result(), o), want, flies) for o in ORDERS]; say(name, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        got = words(control.result()); say("one group deeper", not unlike(got, deeper, PENDING) and bool(unlike(got, want, PENDING)), unlike(got, want, PENDING))
        for n, p in faults.items(): u = unlike(words(p.result()), want, PENDING); say(f"fault, {n}", bool(u), u or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
