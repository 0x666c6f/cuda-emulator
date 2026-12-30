# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved

Four stores with a cache hint, 19 vectors, 32 lanes, each store alone between guards: against the bytes of a GB10. Controls: stores of half and of twice the width, as on the GB10, and three wrong stores in the header."""
import concurrent.futures, lzma, os, pathlib, shutil, struct, subprocess, sys, tempfile
HERE, BUILD, CONFIG = pathlib.Path(__file__).resolve().parent, pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]; LANES, CELL, STORES, FROM = 32, 64, 4, 512
SIZES = [2, 4, 2, 4, 4, 8, 4, 8, 8, 16, 8, 16, 16, 16, 8, 16, 16, 4, 4]; ORDERS = "legacy", "descending", "seeded:7", "interleaved:3"
LINE = "    *ptr = value; "
FAULTS = {"the next vector of 16 bytes too": LINE + "if constexpr (sizeof(T) == 16) ptr[1] = value;", "the next element of every type too": LINE + "ptr[1] = value;", "the first half alone": "    const T all = value; memcpy((void*)ptr, &all, (sizeof(T) + 1) / 2);"}
bad = []
def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
def run(*c):
    p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
    if p.returncode: sys.exit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")


def rule(width=lambda size, place: size):
    """The bytes by the text of kernel.cu, without a compiler. For the controls, a store writes width(size, place) bytes of the source."""
    data = bytearray(((i // 2 + 1) * 0x9E3779B97F4A7C15 & (1 << 64) - 1) >> (47 if i % 2 else 21) & 255 for i in range(FROM))
    for n, v in enumerate((0, 2**64 - 1, 0x8000800080008000, 0x8000000080000000, 1 << 63, 0x7C017C017C017C01, 0x7F817F817F817F81, 0x7F8000017F800001, 0xFF800001FF800001, 0x7FF0000000000001)): data[16 * (3 * n + 1):16 * (3 * n + 2)] = struct.pack("<QQ", v, v)
    data = bytes(0x5A if b == 0xA5 else b for b in data); out = bytearray(data)
    for size in SIZES:
        block = bytearray(b"\xA5" * LANES * CELL)
        for lane in range(LANES): at = 16 + lane % (16 // size) * size; w = width(size, at); block[lane * CELL + at:lane * CELL + at + w] = data[16 * lane:16 * lane + w]
        out += block * STORES
    return bytes(out)


def unlike(got, want):
    """How many bytes: of a value, and of a guard"""
    if len(got) != len(want): return -1, -1
    n = [i - FROM for i in range(len(want)) if got[i] != want[i]]; value = 0
    for i in n:
        size = SIZES[i // (STORES * LANES * CELL)] if i >= 0 else 1; at = 16 + i // CELL % LANES % (16 // size) * size; value += at <= i % CELL < at + size
    return value, len(n) - value
def text(u): return "the bytes of the GB10" if u == (0, 0) else f"{u[0]} bytes of a value and {u[1]} of a guard unlike"
def words(program, order="legacy"): return subprocess.run([program], capture_output=True, timeout=120, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}).stdout
def package(work):
    run("cmake", "--install", BUILD, "--config", CONFIG, "--prefix", work / "first"); (work / "first").rename(work / "moved"); return work / "moved"
def project(work, moved, name, *more):
    own = work / name; own.mkdir(); [shutil.copy(HERE / f, own) for f in ("CMakeLists.txt", "kernel.cu", "main.cpp")]
    run("cmake", "-S", own, "-B", own / "out", f"-DCMAKE_BUILD_TYPE={CONFIG}", f"-DCMAKE_PREFIX_PATH={moved}", *more); run("cmake", "--build", own / "out", "--parallel", 2)
    if str(moved) not in (own / "out/CMakeCache.txt").read_text(): sys.exit("the project took another package")
    return own / "out"
def fault(work, moved, n, name):
    other = work / f"fault{n}"; shutil.copytree(moved, other); header = other / "include/cuda-emulator/cache_hints.h"; t = header.read_text()
    if t.count(LINE) != 1: sys.exit("the store is not in the header")
    header.write_text(t.replace(LINE, FAULTS[name])); return project(work, other, f"faulty{n}", "-DFAULTY=ON")


gb10, narrow, wide = (lzma.decompress((HERE / f"gb10-{n}.xz").read_bytes()) for n in ("words", "narrow", "wide"))
half, twice = rule(lambda s, at: s // 2), rule(lambda s, at: 2 * s if s < 16 and at % (2 * s) == 0 else s); WRONG = {"narrow": (narrow, half, (10496, 0)), "wide": (wide, twice, (0, 4352))}
say("rule", rule() == gb10, text(unlike(rule(), gb10)))
for k, (seen, ruled, count) in WRONG.items(): say(f"{k} on the GB10", seen == ruled and unlike(seen, gb10) == count, text(unlike(seen, gb10)))
with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(2) as pool:
    work = pathlib.Path(folder); moved = package(work); right = pool.submit(project, work, moved, "right"); faults = {n: pool.submit(fault, work, moved, i, n) for i, n in enumerate(FAULTS)}; out = right.result()
    for k in ("plain", "races"): u = [unlike(words(out / k, o), gb10) for o in ORDERS]; say(k, all(x == (0, 0) for x in u), f"{text(max(u))}, in {len(ORDERS)} orders of the lanes")
    for k, (seen, _, _) in WRONG.items(): got = words(out / k); say(k, got == seen, f"{text(unlike(got, gb10))}, the same as on the GB10: {got == seen}")
    for name, count in zip(FAULTS, ((0, 12288), (0, 20992), (10496, 0))): u = unlike(words(faults[name].result() / "plain"), gb10); say(f"fault, {name}", u == count, text(u))
print(len(bad), "not as expected"); sys.exit(bool(bad))
