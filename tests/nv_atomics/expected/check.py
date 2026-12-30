# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE [forget]     words of main.cu from a device

What a compare_exchange leaves in `expected`, in the word and beside both, for the 24 legal pairs of orders, against a rule and the digests of a GB10. The programs have the headers and libraries of the moved package alone.
Controls: a program that loses `expected`, as on the GB10, and faults put into the header of the package."""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; FULL = (1 << 64) - 1; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
SIZES, PAIRS, FORMS, PLACES, THREADS, WORDS = (1, 2, 4, 8, 16), 24, 2, 4, 64, 5
SUCCESS, FAILURE = ("relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"), ("relaxed", "consume", "acquire", "seq_cst")
PLACE, NAMES = ("a variable", "shared", "global", "the word itself"), ("the word", "the word", "expected", "expected", "success or guards")
STORE = "  memcpy(static_cast<void*>(expected), &want, sizeof want);  // also where it stored, as nvcc does\n"
FAULTS = {"stored only where it fails": "  if (!done)" + STORE[1:], "release and seq_cst lose it": "  if (!(success_order == 3 && failure_order == 5))" + STORE[1:], "acq_rel and relaxed lose it": "  if (!(success_order == 4 && failure_order == 0))" + STORE[1:],
          "never stored": "", "the desired value comes back": STORE.replace("&want", "&value"), "the byte behind it is written too": STORE + "  reinterpret_cast<unsigned char*>(expected)[sizeof want] = 0;\n",
          "a failed one stores in the word": STORE + "  if (!done) emu::nv_atomics::put(word, value, {2u, 0});\n"}


def some(x):
    x &= FULL; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & FULL; x = (x ^ x >> 27) * 0x94D049BB133111EB & FULL
    return x ^ x >> 31


def rule(forget=False):
    out = array.array("Q")
    for i in range(len(SIZES) * PAIRS * FORMS * PLACES * 2 * THREADS):
        s, t, place = (i + 1) * 16, i % THREADS, i // THREADS // 4 % PLACES; size = SIZES[i // THREADS // (FORMS * PLACES * 2) // PAIRS]; full = (1 << 8 * size) - 1; each = 16 // size
        cell, other = some(s + 2) | some(s + 3) << 64, some(s + 8) | some(s + 9) << 64; at, to = 8 * size * (t % each), 8 * size * (t // 4 % each)
        old = cell >> at & full; compare = old ^ 1 << some(i + 1) % (8 * size) if t % 4 == 1 else (some(s + 12) | some(s + 13) << 64) & full if t % 4 == 2 else old
        if place == 3: compare = old
        done = old == compare; new = (some(s + 14) | some(s + 15) << 64) & full if done else old; back = compare if forget else old
        if place == 3: new = new if forget else back
        else: other = other & ~(full << to) | back << to
        cell = cell & ~(full << at) | new << at; out.extend([cell & FULL, cell >> 64, other & FULL, other >> 64, done])
    return out.tobytes()


def unlike(got, want):
    if len(got) != len(want): return f"{len(got)} bytes, not {len(want)}"
    if got == want: return ""
    a, b = array.array("Q", got), array.array("Q", want); wrong = [i for i in range(len(a)) if a[i] != b[i]]; i = wrong[0]; n = i // WORDS // THREADS; pair = n // 16 % PAIRS
    return f"{len(wrong)} words unlike in {len({w // WORDS // THREADS // 16 % PAIRS for w in wrong})} pairs, first {NAMES[i % WORDS]}: {SIZES[n // 16 // PAIRS]} bytes, {SUCCESS[pair // 4]} and {FAILURE[pair % 4]}, expected in {PLACE[n // 4 % 4]}, lane {i // WORDS % THREADS}"


def main():
    digest = lambda data: hashlib.sha256(data).hexdigest(); gb10 = (HERE / "gb10.txt").read_text().split()
    if sys.argv[1] == "judge": sys.exit(unlike(pathlib.Path(sys.argv[2]).read_bytes(), rule(len(sys.argv) > 3)) or None)
    cxx, build, config = sys.argv[1:4]; want, forgets = rule(), rule(True); bad = []
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
    say("the rule", digest(want) == gb10[0], f"{len(want) // 8:,} words of the GB10"); say("the rule without `expected`", digest(forgets) == gb10[1], "those of the GB10's control")
    core = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)
    with tempfile.TemporaryDirectory(prefix="nv-atomics-expected-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
        def program(name, fault=None, *more):
            inside = moved / "include/cuda-emulator"
            if fault is not None:
                shutil.copytree(inside, work / f"include-{name}"); inside = work / f"include-{name}"; text = (inside / "nv_atomics.h").read_text()
                if text.count(STORE) != 1: raise SystemExit(f"{text.count(STORE)} places for a fault")
                (inside / "nv_atomics.h").write_text(text.replace(STORE, fault))
            races = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if name == "races" else []
            run(cxx, "-std=c++17", "-w", "-O0" if config == "Debug" or fault is not None else "-O2", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{inside}", f"-I{inside}/include", "-include", "nvcc.h",
                *races, *more, "-x", "c++", "-c", HERE / "main.cu", "-o", work / f"{name}.o")
            run(cxx, "-pthread", work / f"{name}.o", "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", work / name); return work / name
        def words(path, order="legacy"):
            p = subprocess.run([path], capture_output=True, timeout=120, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, core))
            return p.stdout if not p.returncode else p.stderr
        real = {k: pool.submit(program, k) for k in ("plain", "races")}; control = pool.submit(program, "forgets", None, "-DFORGET"); faults = {n: pool.submit(program, f"fault{i}", f) for i, (n, f) in enumerate(FAULTS.items())}
        for k, p in real.items(): u = [unlike(words(p.result(), o), want) for o in ORDERS]; say(k, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        say("a program that loses `expected`", words(control.result()) == forgets, "the words of the GB10's control")
        for n, p in faults.items(): u = unlike(words(p.result()), want); say(f"fault, {n}", "words unlike" in u, u or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
