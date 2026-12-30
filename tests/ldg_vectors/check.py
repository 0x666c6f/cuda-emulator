"""Repeat the syntax, byte and abort checks on build headers and a moved installation."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TYPES = ("uint2", "float2", "uint4", "float4")
ALIGN = "__ldg: misaligned vector weight"
RANGE = "an __ldg of what is no weight: a kernel may have written it, and takes a plain load"
# Two endpoint records per type, in member order. Compare float bits including both zeros.
WORDS = (
    0x01234567, 0x89abcdef, 0xfedcba98, 0x76543210,
    0x80000000, 0x3fc00000, 0xc0100000, 0x00000000,
    0x10203040, 0x51627384, 0x95a6b7c8, 0xd9eafb0c,
    0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00,
    0x00000000, 0x80000000, 0x3e000000, 0xc0600000,
    0xc1000000, 0x41820000, 0x80000000, 0x00000000,
)
EXPECTED = struct.pack("<24I", *WORDS)
# More accepted loads of each type: what is special, then the array and the element. Arrays 2 and 3 are what the host
# writes over element 1 of 0 and 1 while they are registered.
RECORDS = (
    ("second place", 0, 1), ("const", 0, 1), ("third launch", 0, 2), ("changed after a launch", 2, 1),
    ("changed before a launch", 3, 1), ("set again after a clear", 0, 0), ("first host thread", 0, 2),
    ("second host thread", 1, 2), ("second after the first cleared", 1, 0),
)
LOADS = [(vector, name, [0x2000005A | t << 24 | array << 20 | element << 16 | i << 8 for i in range(int(vector[-1]))])
         for t, vector in enumerate(TYPES) for name, array, element in RECORDS]
OVER = ("top", "replaced", "cleared", "other", "ownclear")
# With a check left out, how many of the 54 refusals come to the line behind it. None of them loads.
CONTROLS = {"no-range": 40, "no-alignment": 10, "nothing": 54}
MISALIGNED = ("host4", "const4", "plus4", "plus8", "both")
# The whole path from the call to the read. For four components at +4 and +8 this text is what ties __ldg to the check
# that the refusals ask: there is no object at such an address, so __ldg is not called with one.
PATH = {
    "__forceinline__ void check_load(const T* p) {":
        'check_weight(p, sizeof(T)); if constexpr (vector_weight<std::remove_cv_t<T>>) '
        'if (reinterpret_cast<uintptr_t>(p) % sizeof(T)) stop("__ldg: misaligned vector weight");',
    " __ldg(const T* p) {":
        'emu::check_load<T>(p); if constexpr (emu::vector_weight<std::remove_cv_t<T>>) { std::remove_cv_t<T> value; '
        'memcpy(static_cast<void*>(&value), p, sizeof value); return value; } else { return *p; }',
}
# The rule of a load with one fault each, in numbers alone: how many of the added cases differ, and the first.
FAULTS = {
    "sum": (4, "uint2 top"),
    "all16": (8, "uint2 second place"),
    "shared": (16, "uint2 first host thread"),
    "constlost": (2, "uint2 const4"),
    "once": (16, "uint2 const"),
    "snapshot": (8, "uint2 changed after a launch"),
}


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, timeout=30, env=dict(os.environ, LC_ALL="C"))


def added_cases():
    """The loading host thread's range, the last range of any host thread, launches since its own registration, the address,
    whether the type is const, what was there at the registration, and the result. No result of a refused case is a word."""
    for vector in TYPES:
        w = 4 * int(vector[-1])
        a, b, none = (0x10000, 3 * w), (0x20000, 3 * w), (0, 0)
        for case in (
                ("second place", a, a, 0, a[0] + w, False, "a1", "a1"), ("const", a, a, 1, a[0] + w, True, "a1", "a1"),
                ("third launch", a, a, 2, a[0] + 2 * w, False, "a2", "a2"),
                ("changed after a launch", a, a, 3, a[0] + w, False, "a1", "new a1"),
                ("changed before a launch", b, b, 0, b[0] + w, False, "b1", "new b1"),
                ("set again after a clear", a, a, 0, a[0], False, "a0", "a0"),
                ("first host thread", a, b, 0, a[0] + 2 * w, False, "a2", "a2"),
                ("second host thread", b, b, 0, b[0] + 2 * w, False, "b2", "b2"),
                ("second after the first cleared", b, none, 1, b[0], False, "b0", "b0"),
                ("top", a, a, 0, 2**64 - w, False, "", "range"), ("replaced", b, b, 0, a[0] + w, False, "", "range"),
                ("cleared", none, none, 0, a[0] + w, False, "", "range"), ("other", a, b, 1, b[0] + w, False, "", "range"),
                ("ownclear", none, a, 0, a[0] + w, False, "", "range"),
                ("const4", (a[0], 64), (a[0], 64), 0, a[0] + 4, True, "", "align")):
            if case[0] != "const4" or w == 8:
                yield vector, w, case


def outcome(w, case, fault):
    _, own, last, launches, address, const, then, now = case
    base, size = last if fault == "shared" else own
    if fault == "once" and launches:
        base = size = 0
    if fault == "sum":
        inside = address >= base and (address + w) % 2**64 <= (base + size) % 2**64
    else:
        inside = 0 < base <= address and address + w <= base + size
    if not inside:
        return "range"
    if address % (16 if fault == "all16" else w) and not (const and fault == "constlost"):
        return "align"
    return then if fault == "snapshot" else now if then else "passed"


def model():
    for fault, want in {None: (0, ""), **FAULTS}.items():
        differ = [f"{vector} {case[0]}" for vector, w, case in added_cases() if outcome(w, case, fault) != case[-1]]
        got = (len(differ), differ[0] if differ else "")
        require(got == want, f"model, {fault}: {got}, not {want}")


def syntax(cxx, headers):
    for vector in ("uint2", "uint3"):
        for explicit in (0, 1):
            p = run(cxx, "-std=c++17", "-fsyntax-only", "-fdiagnostics-color=never",
                    "-I", headers, "-I", headers / "include", f"-DVECTOR={vector}",
                    f"-DEXPLICIT={explicit}", HERE / "probe.cpp")
            if vector == "uint2":
                ok = p.returncode == 0
            else:
                ok = (p.returncode == 1 and b"error: no matching function for call to" in p.stderr
                      and b"__ldg" in p.stderr and b"uint3" in p.stderr)
            require(ok, f"{vector} explicit={explicit}: exit {p.returncode}, {p.stderr!r}")


def path(headers):
    text = (headers / "cuda_emu.h").read_text()
    for head, want in PATH.items():
        require(text.count(head) == 1, f"cuda_emu.h has {text.count(head)} times {head!r}")
        rest = text[text.index(head) + len(head):]
        depth = 1
        for end, letter in enumerate(rest):
            depth += (letter == "{") - (letter == "}")
            if not depth:
                break
        got = " ".join(re.sub(r"//[^\n]*|/\*.*?\*/", "", rest[:end], flags=re.S).split())
        require(got == want, f"{head!r} is\n{got}\nand not\n{want}")


def calls(program):
    """__ldg itself, at live objects alone."""
    count = {"refused": 0, "accepted": 0, "wrong callers": 0}
    for vector in TYPES:
        n = int(vector[-1])
        words = struct.pack(f"<{n}I", *(0x2000005A | i << 8 for i in range(n)))
        stop = f"cuda_emu: {{}} (block 0.0.0, thread 0, warp 0, lane 0)\n{{}} reads\n"
        cases = [(mode, "refused", -signal.SIGABRT, b"", stop.format(RANGE, 0)) for mode in ("outside", "short", "outside-const")]
        if n == 2:
            cases += [(mode, "refused", -signal.SIGABRT, b"", stop.format(ALIGN, 0)) for mode in ("host4", "const4")]
        cases += [(mode, "accepted", 0, words, "returned, 1 reads\n") for mode in ("accepted", "accepted-const")]
        cases += [("reads-first", "wrong callers", -signal.SIGABRT, b"", stop.format(RANGE, 1)),
                  ("never-asks", "wrong callers", 3, words, "returned, 1 reads\n")]
        for mode, kind, *want in cases:
            p = run(program, vector, mode)
            require([p.returncode, p.stdout, p.stderr.decode()] == want,
                    f"call, {vector} {mode}: exit {p.returncode}, stdout {p.stdout.hex()}, stderr {p.stderr!r}")
            count[kind] += 1
    require(list(count.values()) == [16, 8, 8], f"observed {count}")
    print("__ldg at live objects: 16 refused with 0 reads, 8 accepted with 1, 8 wrong callers told")


def check(program):
    p = run(program)
    require(p.returncode == 0 and not p.stderr and p.stdout == EXPECTED,
            f"endpoint exit {p.returncode}, stderr {p.stderr!r}, bytes {p.stdout.hex()}")
    p = run(program, "lifetime")
    at = 0
    for vector, name, words in LOADS:
        got = p.stdout[at:at + 4 * len(words)]
        require(got == struct.pack(f"<{len(words)}I", *words),
                f"{vector} {name}: byte {at}, want {[f'{w:08x}' for w in words]}, got {got.hex()}, exit {p.returncode}, stderr {p.stderr!r}")
        at += len(got)
    require(p.returncode == 0 and not p.stderr and at == len(p.stdout) == 432, f"lifetime exit {p.returncode}, {len(p.stdout)} bytes")

    def asks(vector, mode, reason, *control):
        """The check alone: it stops for this reason, or without one it lets the address pass. Nothing is loaded."""
        p = run(program, vector, mode, *control)
        want = (3, b"passed the load check\n", b"") if reason is None else (
            -signal.SIGABRT, b"", f"cuda_emu: {reason} (block 0.0.0, thread 0, warp 0, lane 0)\n".encode())
        require((p.returncode, p.stdout, p.stderr) == want,
                f"{vector} {mode}{' '.join(('', *control))}: exit {p.returncode}, stdout {p.stdout!r}, stderr {p.stderr!r}")

    first, added = [], []
    for vector in TYPES:
        cases = [("host4", ALIGN)] if vector.endswith("2") else []
        cases.append(("plus4", ALIGN))
        if vector.endswith("4"):
            cases.append(("plus8", ALIGN))
        cases.extend((name, RANGE) for name in ("below", "short", "empty", "none", "wrap", "both"))
        first.extend((vector, *case) for case in cases)
        added.extend((vector, mode, RANGE) for mode in OVER)
        if vector.endswith("2"):
            added.append((vector, "const4", ALIGN))
    require((len(first), len(added)) == (32, 22), f"{len(first)} refusals and {len(added)} added")
    jobs = [*first, *added]
    for control, want in CONTROLS.items():
        passed = 0
        for vector, mode, reason in first + added:
            if control == "nothing" or (control == "no-alignment" and reason == ALIGN):
                reason = None
            elif control == "no-range":
                reason = ALIGN if mode in MISALIGNED else None
            jobs.append((vector, mode, reason, control))
            passed += reason is None
        require(passed == want, f"{control}: {passed} pass, not {want}")
    require(len(jobs) == 4 * 54, f"{len(jobs)} programs")
    with ThreadPoolExecutor(4) as pool:  # each is a process of its own
        list(pool.map(lambda job: asks(*job), jobs))
    print("uint2 2 accepted, uint3 2 rejected, 8 endpoints / 96 bytes, 4 shifted, 4 scalar, 32 refusals; "
          "added: 36 loads / 432 bytes, 22 refusals, 6 faults of the rule told apart; no refusal loads, and with a check left out 40, 10 and 54 pass")


def installed(cxx, build, config):
    """In a new folder of the build tree: removed when all is right, and left for inspection when not."""
    work = Path(tempfile.mkdtemp(prefix="ldg-", dir=build))
    try:
        moved_package(cxx, build, config, work)
    except BaseException:
        print(f"what was built is still in {work}", file=sys.stderr)
        raise
    shutil.rmtree(work)


def moved_package(cxx, build, config, work):
    # Fresh paths, no fallback to another prefix.
    stage, moved = work / "stage", work / "moved package"
    src, out = work / "consumer", work / "build"
    src.mkdir()
    for file in (HERE / "CMakeLists.txt", HERE / "check.cpp", HERE / "caller.cpp", HERE.parent / "api.cpp"):
        shutil.copyfile(file, src / file.name)
    subprocess.run(["cmake", "--install", build, "--prefix", stage] +
                   (["--config", config] if config else []), check=True, timeout=30)
    stage.rename(moved)
    headers = moved / "include" / "cuda-emulator"
    for name in ("cuda_emu.h", "include/cuda_runtime.h", "api.h", "cuda_builtins.h", "shared_races.h"):
        require((headers / name).read_bytes() == (HERE.parents[1] / "emu" / name).read_bytes(),
                f"stale header {name}")
    syntax(cxx, headers)
    subprocess.run(["cmake", "-G", "Unix Makefiles", "-S", src, "-B", out,
                    f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_BUILD_TYPE={config}",
                    f"-DMOVED={moved}"], check=True, timeout=30)
    subprocess.run(["cmake", "--build", out, "--parallel", "1"], check=True, timeout=60)
    p = run(out / "ldg_api")
    require(p.returncode == 0 and not p.stdout and not p.stderr, f"installed API: {p}")
    check(out / "ldg_vectors")
    calls(out / "ldg_caller")
    path(headers)


if __name__ == "__main__":
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    for key in ("CPATH", "CPLUS_INCLUDE_PATH", "CXXFLAGS"):
        os.environ.pop(key, None)
    model()
    if sys.argv[2] == "--installed":
        installed(sys.argv[1], Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "")
    else:
        syntax(sys.argv[1], Path(sys.argv[2]))
        check(Path(sys.argv[3]))
        calls(Path(sys.argv[4]))
        path(Path(sys.argv[2]))
