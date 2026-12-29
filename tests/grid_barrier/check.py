# SPDX-License-Identifier: Apache-2.0
"""A barrier of all blocks of a cooperative launch.

    python3 -IB tests/grid_barrier/check.py CXX LIBRARY RACES_LIBRARY   the emulator
    python3 -IB tests/grid_barrier/check.py --judge WORDS               what main.cpp gave on a device
    python3 -IB tests/grid_barrier/check.py --faults CXX                the emulator with one fault each

What must come out is worked out here round by round, with no threads. golden.txt has the digest of a GB10's words."""
import concurrent.futures, functools, hashlib, os, pathlib, resource, shutil, signal, struct, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FULL = 0xFFFFFFFF
FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
RACES = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
SOURCES = "api cuda_emu surface runtime_core texture cooperative_groups_fp64 mma_sync launch_memory".split()
SHAPES = [(2, 32, 2), (2, 256, 9), (1, 64, 3), (5, 96, 8), (12, 64, 6)]  # blocks, threads, rounds
ORDERS = ["legacy", "ascending", "descending", "seeded:17", "interleaved:5"]
NOT, FEW, GONE, FIRST = "in a launch that is not cooperative", "needs emu::blocks_together with at least as many blocks as its grid has", "waits for a block that has ended", "without thread 0 of the block"
# The message, and the most threads that may have written before the barrier. Behind it none may have, in any of these.
STOPS = {"ordinary": (NOT, 0), "ordinary side by side": (NOT, 0), "ordinary arrival": (NOT, 0), "ordinary wait": (NOT, 0), "ordinary with work": (NOT, 1), "ordinary after a cooperative one": (NOT, 0),
         "too few side by side": (FEW, 0), "none side by side": (FEW, 0), "a block leaves": (GONE, 64), "a block meets once less": (GONE, 128), "thread 0 leaves": (FIRST, 126), "thread 0 leaves between the parts": (FIRST, 128),
         "a second arrival": ("a second arrival at the grid barrier", 128), "a wait alone": ("without an arrival before it", 128), "an old arrival": ("for another arrival than the last one", 128), "on the host": ("outside a running lane", 0)}
ENDS = {"control": (128, 126), "arrives and leaves": (128, 64)}
RACY = {"race: no barrier": "a data race", "race: read before the wait": "a data race", "race: write behind the arrival": "a data race", "race: none": None}


def mix(x):
    x = (x ^ x >> 15) * 0x2C1B3C6D & FULL
    x = (x ^ x >> 12) * 0x297A2D39 & FULL
    return x ^ x >> 15


@functools.lru_cache(None)
def expected():
    out = []
    for blocks, n, rounds in SHAPES:
        x = [mix(i + 1) for i in range(blocks * n)]
        for r in range(rounds): x = [mix(x[i] + x[(i // n + 1) % blocks * n + (i % n * 5 + r) % n] & FULL) for i in range(blocks * n)]
        out += x + [1] * (blocks * n)
        x, own = [mix(i + 7) for i in range(blocks * n)], [0] * (blocks * n)
        for r in range(rounds):
            for i in range(blocks * n):
                for k in range((i // n * 3 + r) % 7): own[i] = mix(own[i] + k + i & FULL)
            x = [mix((x[i] + x[(i // n - 1) % blocks * n + i % n] & FULL) ^ own[i]) for i in range(blocks * n)]
        out += x + [1] * (blocks * n)
    return struct.pack(f"<{len(out)}I", *out)


def need(value, *message):
    if not value: sys.exit(" ".join(map(str, message)))


def unlike(got): want = expected(); return sum(got[i:i + 4] != want[i:i + 4] for i in range(0, max(len(got), len(want)), 4))
def judge(got):
    need(not unlike(got), unlike(got), "words are not what they must be")
    need(hashlib.sha256(got).hexdigest() == (HERE / "golden.txt").read_text().split()[0], "not the digest of the GB10")


def build(cxx, core, folder, name, source, library, *more, races=None):
    p = subprocess.run([cxx, *FLAGS, *more, *(RACES if races else []), "-I", core, "-I", core / "include", "-x", "c++", "-c", HERE / source, "-o", folder / f"{name}.o"], capture_output=True, text=True)
    need(p.returncode == 0, name, p.stderr[:1500])
    p = subprocess.run([cxx, folder / f"{name}.o", *([races] if races else []), library, "-pthread", "-o", folder / name], capture_output=True, text=True)
    need(p.returncode == 0, name, p.stderr[:1500])
    return folder / name


def words(program, order="legacy"): return subprocess.run([program], capture_output=True, timeout=100, env={"CUDA_EMU_WARP_ORDER": order})


def wrong_ends(program, races, orders=("legacy", "descending", "interleaved:5")):
    """The cases that do not end as they must."""
    bad = []
    for order in orders:
        for kind, rule in {**STOPS, **ENDS, **(RACY if races else {})}.items():
            p = subprocess.run([program, kind], capture_output=True, text=True, timeout=100, env={"CUDA_EMU_WARP_ORDER": order})
            code, before, behind = map(int, p.stdout.split())
            if kind in STOPS: right = code == -signal.SIGABRT and rule[0] in p.stderr and before <= rule[1] and behind == 0
            elif kind in ENDS: right = (code, before, behind) == (0, *rule)
            else: right = code == (-signal.SIGABRT if rule else 0) and (rule or "") in p.stderr
            if not right and kind not in bad: bad.append(kind)
    return bad


def emulator(cxx, library, races):
    with tempfile.TemporaryDirectory(prefix="grid-barrier-") as tmp, concurrent.futures.ThreadPoolExecutor(4) as pool:
        tmp, core = pathlib.Path(tmp), ROOT / "emu"

        def right(name, *more, races=None):
            program = build(cxx, core, tmp, name, "main.cpp", library, *more, races=races)
            for order in ORDERS:
                p = words(program, order); need(p.returncode == 0, name, order, p.stderr.decode()); judge(p.stdout)
            return f"{name}: {len(expected()) // 4} words of a GB10 in {len(ORDERS)} orders"

        def control(number):
            got = words(build(cxx, core, tmp, f"without{number}", "main.cpp", library, "-O1", f"-DWITHOUT={number}")); n = unlike(got.stdout)
            need(got.returncode == 0 and n, "control", number, "is not noticed"); return f"control {number}: {n} words unlike"

        def ends(name, *more, races=None):
            bad = wrong_ends(build(cxx, core, tmp, name, "stops.cpp", library, *more, races=races), races)
            need(not bad, name, "do not end as they must:", bad); return f"{name}: {len(STOPS)} wrong uses stop with nothing done behind the barrier"
        for line in [pool.submit(right, "O0", "-O0"), pool.submit(right, "O2", "-O2"), pool.submit(right, "races", "-O2", races=races), *(pool.submit(control, n) for n in (1, 2, 3)), pool.submit(ends, "stops", "-O2"),
                     pool.submit(ends, "stops_races", "-O2", races=races)]: print(line.result())


# Name: the file, a text in it and its replacement.
FAULTS = {
    "an ordinary launch has the barrier": ("cuda_emu.cpp", "barrier(meets ? new Grid", "barrier(true ? new Grid"),
    "the next launch is cooperative too": ("cuda_emu.cpp", "~OfLaunch() { grid_of_launch = nullptr; }", "~OfLaunch() {}"),
    "too few blocks are taken": ("cuda_emu.cpp", "(all > 256u || all > together.blocks)", "all > 256u"),
    "one block less is enough": ("cuda_emu.cpp", "if (++grid.arrived == grid.here.size())", "if (++grid.arrived + 1u >= grid.here.size())"),
    "nobody waits": ("cuda_emu.cpp", "while (grid.generation == arrival) {", "while (false) {"),
    "only the first generation waits": ("cuda_emu.cpp", "while (grid.generation == arrival) {", "while (arrival == 1u && grid.generation == arrival) {"),
    "the block does not meet before it arrives": ("cuda_emu.cpp", "  named_barrier(0);  // of the threads that have not ended\n", ""),
    "the block does not meet behind the wait": ("cuda_emu.cpp", "  named_barrier(0);\n  if (!grid_arrival.seen) stop(kNoFirst);\n", ""),
    "a block that ended is waited for": ("cuda_emu.cpp", "if (grid.ended[b] && !grid.here[b]) stop(", "if (false) stop("),
    "an old arrival is taken": ("cuda_emu.cpp", "  if (arrival != grid_arrival.generation) stop(", "  if (false) stop("),
    "the race check does not see the arrival": ("shared_races.cpp", "  races_cluster_arrive(B.cur->tid.x / 32u, 1u", "  if (false) races_cluster_arrive(B.cur->tid.x / 32u, 1u"),
    "the race check does not see the wait": ("shared_races.cpp", "  races_cluster_wait(B.cur->tid.x / 32u, 1u", "  if (false) races_cluster_wait(B.cur->tid.x / 32u, 1u"),
}


def faults(cxx):
    with tempfile.TemporaryDirectory(prefix="grid-barrier-") as tmp:
        def one(item):
            i, (name, (file, old, new)) = item
            core = pathlib.Path(tmp) / f"{i}" / "emu"; shutil.copytree(ROOT / "emu", core); text = (core / file).read_text()
            need(text.count(old) == 1, name, "has not one place"); (core / file).write_text(text.replace(old, new))
            for s in [*SOURCES, "shared_races"]: subprocess.run([cxx, *FLAGS, "-O1", "-I", core, "-I", core / "include", "-c", core / f"{s}.cpp", "-o", core / f"{s}.o"], check=True)
            library, races = core / "all.a", core / "races.a"
            subprocess.run(["ar", "rcs", library, *(core / f"{s}.o" for s in SOURCES)], check=True), subprocess.run(["ar", "rcs", races, core / "shared_races.o"], check=True)
            p = words(build(cxx, core, core, "main", "main.cpp", library, "-O1", races=races)); seen = ["words"] if p.returncode or p.stdout != expected() else []
            return name, seen + wrong_ends(build(cxx, core, core, "stops", "stops.cpp", library, "-O1", races=races), True)
        with concurrent.futures.ThreadPoolExecutor(4) as pool: found = list(pool.map(one, enumerate(FAULTS.items())))
    for name, seen in found: print(f"{'ok' if seen else 'NOT NOTICED'} {name}: {', '.join(seen)}")
    return not all(seen for _, seen in found)


if __name__ == "__main__":
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    if sys.argv[1] == "--judge": judge(pathlib.Path(sys.argv[2]).read_bytes()), print("the words of the device are what they must be")
    elif sys.argv[1] == "--faults": sys.exit(faults(sys.argv[2]))
    else: emulator(*sys.argv[1:4])
