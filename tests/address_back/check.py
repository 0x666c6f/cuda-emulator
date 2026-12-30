# SPDX-License-Identifier: Apache-2.0
"""From an address in one memory back to a pointer, and the old names of the block votes.

    python3 -IB tests/address_back/check.py CXX LIBRARY RACES_LIBRARY    the emulator
    python3 -IB tests/address_back/check.py --judge WORDS CLUSTER_WORDS  what main.cpp and cluster.cpp gave on a device
    python3 -IB tests/address_back/check.py --faults CXX                 the emulator with one fault each

What must come out is worked out here from the sizes and places in kernel.cu, and golden.txt has the digests of a GB10's words."""
import concurrent.futures, hashlib, os, pathlib, resource, shutil, signal, struct, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
RACES = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
NAMES = ["CUDA_EMU_ENABLE_ADDRESS_SPACES", "CUDA_EMU_ENABLE_SYNCTHREADS_NAMES", "CUDA_EMU_ENABLE_SYNCTHREADS_COUNT", "CUDA_EMU_ENABLE_SYNCTHREADS_AND", "CUDA_EMU_ENABLE_SYNCTHREADS_OR", "CUDA_EMU_THREADFENCE"]
SHAPES = [(1, 32), (5, 96), (3, 256)]
FULL = 0xFFFFFFFF
SOURCES = "api cuda_emu surface runtime_core texture cooperative_groups_fp64 mma_sync".split()
AWAY, OTHER, VOTE = "that is no place in the shared memory of this block or its cluster", "that is no place in the local memory of this lane", "outside a running block"
STOPS = {"variable of another block": AWAY, "variable of another block, low": AWAY, "launch memory of another block": AWAY, "launch memory of another block, low": AWAY,
         "local of another lane": OTHER, "local of another lane, low": OTHER, "shared from global": AWAY, "shared from local": AWAY, "shared from 0": AWAY, "shared behind the launch": AWAY,
         "local from global": OTHER, "local from shared": OTHER, "global from shared": "in shared or local memory", "global from a variable": "in shared or local memory", "global from local": "in shared or local memory",
         "to local of global": "outside the local memory of this lane", "to local of shared": "outside the local memory of this lane", "shared on the host": "outside a running lane", "local on the host": "outside a running lane",
         "global on the host": "outside a running lane", "count on the host": VOTE, "and on the host": VOTE, "or on the host": VOTE, "two places": "at different barriers", "two votes": "at different barriers", "one is missing": "some threads left the kernel"}


def filled(size, seed): return [((seed + k) * 0x9E3779B1 & FULL) >> 24 for k in range(size)]


def expected():
    words = []
    for blocks, n in SHAPES:
        for me in range(blocks * n):
            t = me % n
            for flags, size, i, count, seed in ((0x1, 8, me, blocks * n, me), (0x10, 1, t, 1024, me + 1), (0x10, 24, t, 256, me + 2), (0x10, 8, t, n, me + 3), (0x100, 4, t % 9, 9, me + 4 + t % 9), (0x100, 24, t % 3, 3, me + 5 + t % 3)):
                total = 0
                for b in filled(size, seed): total = (total * 31 + b) & FULL
                words += [flags, 1, 1, i * size, (count - i) * size << 1 | 1, total, total + 1 & 255]
        words += [(t + 5) % n * 7 + b & 255 for b in range(blocks) for t in range(n)]
        for b in range(blocks):
            rows = []
            for kind in range(8):
                rule = [lambda t: True, lambda t: False, lambda t: t == 0, lambda t: t != n - 1, lambda t: t % 3 == 0, lambda t: t // 32 == 1, lambda t: t == n - 1, lambda t: t % 32 != 7][(kind + b) % 8]
                yes = sum(rule(t) for t in range(n))
                rows += [yes, int(yes == n), int(yes > 0)] * 2
            words += rows * n
    return struct.pack(f"<{len(words)}I", *words)


def expected_peers():
    return b"".join(struct.pack("<2I", 3, ((block ^ 1) * 96 + (t * 7 + 3) % 96) * 0x9E3779B1 & FULL) for block in range(6) for t in range(96))


def need(value, *message):
    if not value: sys.exit(" ".join(map(str, message)))


def judge(main, peers):
    golden = dict(l.split() for l in (HERE / "golden.txt").read_text().splitlines())
    for name, got, want in (("main", main, expected()), ("cluster", peers, expected_peers())):
        unlike = sum(got[i:i + 4] != want[i:i + 4] for i in range(0, max(len(got), len(want)), 4))
        need(not unlike, f"{name}: {unlike} of {len(want) // 4} words are not what they must be")
        need(golden[name] == hashlib.sha256(got).hexdigest(), f"{name}: not the digest of the GB10")


class Build:
    def __init__(self, cxx, tmp, core, library): self.cxx, self.tmp, self.core, self.library = cxx, tmp, core, library
    def __call__(self, name, source, *more, races=None, plain=False, without=None, fails=None):
        first = [f"-D{n}" for n in NAMES if n != without] if plain else ["-include", "nvcc.h"]
        p = subprocess.run([self.cxx, *FLAGS, *more, *(RACES if races else []), "-I", self.core, "-I", self.core / "include", *first, "-c", HERE / source, "-o", self.tmp / f"{name}.o"], capture_output=True, text=True)
        if fails: return need(p.returncode and fails in p.stderr, name, "compiles, or fails otherwise:", p.stderr[:400])
        need(p.returncode == 0, name, p.stderr[:1500])
        p = subprocess.run([self.cxx, self.tmp / f"{name}.o", *([races] if races else []), self.library, "-pthread", "-o", self.tmp / name], capture_output=True, text=True)  # not with -fsanitize=thread
        need(p.returncode == 0, name, p.stderr[:1500])
        return self.tmp / name


def words(program, *args): return subprocess.run([program, *args], capture_output=True, timeout=100)


def stopped(program, kind):
    p = words(program, kind)
    if kind == "control": return p.returncode == 0
    return p.returncode == -signal.SIGABRT and STOPS[kind].encode() in p.stderr


def emulator(cxx, library, races):
    with tempfile.TemporaryDirectory(prefix="address-back-") as tmp, concurrent.futures.ThreadPoolExecutor(4) as pool:
        build = Build(cxx, pathlib.Path(tmp), ROOT / "emu", library)

        def right(name, *more, **how):
            program, peers = build(name, "main.cpp", *more, **how), words(build(name + "-cluster", "cluster.cpp", *more, **how))
            need(peers.returncode == 0, name, peers.stderr.decode())
            for together in ((), ("3",)):
                p = words(program, *together)
                need(p.returncode == 0, name, p.stderr.decode()); judge(p.stdout, peers.stdout)
            return f"{name}: {len(p.stdout) // 4} words, and {len(peers.stdout) // 4} of cluster peers, are those of a GB10"

        def wrong(number):
            got, want = words(build(f"wrong{number}", "main.cpp", "-O1", f"-DWRONG={number}")).stdout, expected()
            unlike = sum(got[i:i + 4] != want[i:i + 4] for i in range(0, len(want), 4))
            need(len(got) == len(want) and unlike, "control", number, "is not noticed")
            return f"control {number}: {unlike} words unlike"

        def refuses(name, *more, **how):
            program = build(name, "stops.cpp", *more, plain=True, **how)
            bad = [k for k in [*STOPS, "control"] if not stopped(program, k)]
            need(not bad, name, "do not stop as they must:", bad, words(program, bad[0]).stderr if bad else "")
            return f"{name}: {len(STOPS)} wrong uses stop"
        jobs = [pool.submit(right, "O0", "-O0"), pool.submit(right, "O2", "-O2"), pool.submit(right, "races", "-O2", races=races), pool.submit(wrong, 1), pool.submit(wrong, 2),
                pool.submit(refuses, "stops", "-O2"), pool.submit(refuses, "stops_races", "-O2", races=races),
                pool.submit(build, "alone", "stops.cpp", without="CUDA_EMU_ENABLE_SYNCTHREADS_OR", plain=True, fails="needs CUDA_EMU_ENABLE_SYNCTHREADS_COUNT")]
        for job in jobs:
            if line := job.result(): print(line)


# Name: the file, a text in it and its replacement.
FAULTS = {
    "a variable is global memory": ("cuda_emu.cpp", "    if (in(w, p, at)) return true;\n  return false;", "    if (in(w, p, at)) return false;\n  return false;"),
    "the number of another block is taken": ("cuda_emu.cpp", "  if (here(whole)) return whole;\n  void* found", "  if (here(whole) || number >> 32) return whole;\n  void* found"),
    "the low bits begin at the wrong place": ("cuda_emu.cpp", "static_cast<uint8_t*>(const_cast<void*>(base)) + at : nullptr", "static_cast<uint8_t*>(const_cast<void*>(base)) + (at ^ 1u) : nullptr"),
    "the number of another lane is taken": ("cuda_emu.cpp", "  if (!p || (number >> 32 && p != whole)) stop(", "  if (number >> 32) return whole;\n  if (!p) stop("),
    "any number is global": ("cuda_emu.cpp", "  if (in_local(p) || spot(p).rank != kNobody || in_block(p)) stop(", "  if (false) stop("),
    "peers of the cluster are nobody": ("cuda_emu.cpp", "spot(p).rank != kNobody; };\n  void* const whole", "spot(p).rank == place.rank; };\n  void* const whole"),
    "the end is no place": ("cuda_emu.cpp", "return p == B.sm + B.sm_size || spot(p)", "return spot(p)"),
    "to_local takes all": ("cuda_emu.cpp", "  if (!own_local(p) && !own_local(static_cast<const char*>(p) - 1)) stop(", "  if (false) stop("),
    "and is or": ("cuda_builtins.h", "((bool)__syncthreads_and((bool)(pred)))", "((bool)__syncthreads_or((bool)(pred)))"),
    "or is and": ("cuda_builtins.h", "((bool)__syncthreads_or((bool)(pred)))", "((bool)__syncthreads_and((bool)(pred)))"),
    "count takes an int": ("cuda_builtins.h", "__syncthreads_count((bool)(pred))", "__syncthreads_count((int)(pred))"),
}


def faults(cxx):
    with tempfile.TemporaryDirectory(prefix="address-back-") as tmp:
        tmp = pathlib.Path(tmp)
        def one(item):
            i, name, (file, old, new) = item
            core = tmp / f"{i}" / "emu"; shutil.copytree(ROOT / "emu", core); text = (core / file).read_text()
            need(text.count(old) == 1, name, "has not one place"); (core / file).write_text(text.replace(old, new))
            for s in SOURCES: subprocess.run([cxx, *FLAGS, "-O1", "-I", core, "-I", core / "include", "-c", core / f"{s}.cpp", "-o", core / f"{s}.o"], check=True)
            library = core / "all.a"; subprocess.run(["ar", "rcs", library, *(core / f"{s}.o" for s in SOURCES)], check=True)
            build = Build(cxx, tmp / f"{i}", core, library); seen = []
            for source, want in (("main.cpp", expected()), ("cluster.cpp", expected_peers())):
                p = words(build(source[:-4], source, "-O1"))
                if p.returncode or p.stdout != want: seen.append(source)
            program = build("stops", "stops.cpp", "-O1", plain=True); seen += [k for k in [*STOPS, "control"] if not stopped(program, k)]
            return name, seen
        with concurrent.futures.ThreadPoolExecutor(4) as pool: found = list(pool.map(one, ((i, n, f) for i, (n, f) in enumerate(FAULTS.items()))))
    for name, seen in found: print(f"{'ok' if seen else 'NOT NOTICED'} {name}: {', '.join(seen)}")
    return not all(seen for _, seen in found)


if __name__ == "__main__":
    # One byte and not 0: with 0 the kernel still starts the crash reporter at each expected abort
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    if sys.argv[1] == "--judge": judge(*(pathlib.Path(f).read_bytes() for f in sys.argv[2:4])), print("the words of the device are what they must be")
    elif sys.argv[1] == "--faults": sys.exit(faults(sys.argv[2]))
    else: emulator(*sys.argv[1:4])
