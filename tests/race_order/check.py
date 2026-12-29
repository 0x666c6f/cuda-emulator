# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py PROGRAM...           each case of check.cpp stops with a data race, or ends, as its table says
python3 -IB check.py --faults CXX LIBRARY  the race check with one fault each: some case must notice it"""
import concurrent.futures, os, pathlib, resource, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-w", "-O1", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-fno-lto", "-pthread", f"-I{EMU}", f"-I{EMU}/include"]
RACES = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
CORE = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)  # one byte: no dump, and the crash reporter of the system stays away
FAULTS = {
    "nothing is released": ("return order == __ATOMIC_RELEASE || order == __ATOMIC_ACQ_REL || order == __ATOMIC_SEQ_CST;", "return false;"),
    "all writes release": ("return order == __ATOMIC_RELEASE || order == __ATOMIC_ACQ_REL || order == __ATOMIC_SEQ_CST;", "return true;"),
    "nothing is acquired": ("return order != __ATOMIC_RELAXED && order != __ATOMIC_RELEASE;", "return false;"),
    "all reads acquire": ("return order != __ATOMIC_RELAXED && order != __ATOMIC_RELEASE;", "return true;"),
    "a store lets the release go on": ("  if (store) w.released = nullptr;\n", ""),
    "an update ends the release": ("  if (store) w.released = nullptr;\n", "  w.released = nullptr;\n"),
    "a store reads": ("if (store || !turns ||", "if (!turns ||"),
    "a store hides the updates before it": ("if (n->turn && !n->tied && !n->store)", "if (n->turn && !n->tied)"),
    "a fence does not go with a store": ("releases(order) ? before(t) : mine.grid;", "releases(order) ? before(t) : nullptr;"),
    "a fence of a block goes to others": ("if (w.last_block == S.block) got", "if (true) got"),
    "a release goes to the fences of other blocks": ("if (w.by_block == S.block) mine.got_block", "if (true) mine.got_block"),
    "a relaxed read keeps nothing for a fence": ("  } else if (!store && w.released) {", "  } else if (false) {"),
    "a swap that fails has the order of one that does not": ("will_write ? success : failure);", "success);")}


def cases(program):
    table = [l.split(" ", 1) for l in subprocess.run([program], capture_output=True, text=True, check=True).stdout.splitlines()]
    def one(i):
        p = subprocess.run([program, str(i)], capture_output=True, text=True, timeout=60, env={**os.environ, "CUDA_EMU_WARP_ORDER": "ascending"}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, CORE))
        ok = p.returncode == -6 and "a data race in" in p.stderr if table[i][0] == "1" else p.returncode == 0 and p.stdout == "fine\n"
        return None if ok else f"{table[i][1]}: {p.stderr.strip()[-200:] or p.stdout.strip() or p.returncode}"
    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool: return len(table), [r for r in pool.map(one, range(len(table))) if r]


def faults(cxx, library):
    text = (EMU / "shared_races.cpp").read_text()
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def run(*c):
            p = subprocess.run(list(map(str, c)), capture_output=True, text=True)
            if p.returncode: sys.exit(p.stderr[-3000:])
        run(cxx, *FLAGS, *RACES, "-c", HERE / "check.cpp", "-o", work / "check.o")
        def fault(i, old, new):
            if text.count(old) != 1: return f"{text.count(old)} places"
            (work / f"{i}.cpp").write_text(text.replace(old, new)); run(cxx, *FLAGS, "-c", work / f"{i}.cpp", "-o", work / f"{i}.o"); run(cxx, "-pthread", work / "check.o", work / f"{i}.o", library, "-o", work / str(i))
            return cases(work / str(i))[1]
        found = dict(zip(FAULTS, pool.map(lambda f: fault(f[0], *f[1]), enumerate(FAULTS.values()))))
    for name, bad in found.items(): print(f"{name}: {bad if isinstance(bad, str) else '; '.join(b.split(':')[0] for b in bad) or 'NOT NOTICED'}")
    return any(isinstance(b, str) or not b for b in found.values())


if __name__ == "__main__":
    if sys.argv[1] == "--faults": sys.exit(faults(*sys.argv[2:]))
    for program in sys.argv[1:]:
        n, bad = cases(program); print(*bad, f"{n} cases, {len(bad)} not as they have to be", sep="\n")
        if bad: sys.exit(1)
