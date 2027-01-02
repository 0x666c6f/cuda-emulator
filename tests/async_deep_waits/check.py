# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py cases FILE              the input of main.cu for a device
python3 -IB check.py judge FILE [deeper]     words of main.cu from a device

Waits for all but the last N groups with N to 63 and beyond, against a rule and the digest of a GB10. Bytes in flight can be old, new or mixed on a device, so they are not compared with it: in the emulator they must be 0xA5."""
import array, concurrent.futures, hashlib, os, pathlib, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; TOOL = HERE.parents[1] / "tools/inline_ptx.py"
rules = {"__name__": "cases"}; exec((HERE / "cases.py").read_text(), rules); FLIES, PENDING = rules["FLIES"], 0xA5A5A5A5; ORDERS = "legacy", "ascending", "descending", "seeded:7", "interleaved:3"
GB10 = "a659a7b6764c920db67fc60c9276c0a0e85ee2ea4390d7c8cc7b21d2f7ed3ce2"  # of the settled words, with FLIES for each one in flight. CUDA 13.5, sm_121
PTX, HELD = "ptx_inline.h", "copies_wait<(N < 0 || N > 63) ? 63 : int(N)>();"
PIPE, LAST = "include/cuda_pipeline_primitives.h", "default: return emu::copies_wait<8>();"
FAULTS = {"64 is 64": (PTX, HELD, "copies_wait<(N < 0 || N > 64) ? 64 : int(N)>();"), "63 is 62": (PTX, HELD, "copies_wait<(N < 0 || N > 62) ? 62 : int(N)>();"), "five bits of the number": (PTX, HELD, "copies_wait<(N < 0 || N > 63) ? 63 : int(N) & 31>();"),
          "a number below 0 is 0": (PTX, HELD, "copies_wait<(N < 0 ? 0 : (N > 63) ? 63 : int(N))>();"), "more than 8 is 8 in PTX too": (PTX, HELD, "copies_wait<(N < 0 || N > 8) ? 8 : int(N)>();"), "from 9 on __pipeline_wait_prior is 9": (PIPE, LAST, "case 8: return emu::copies_wait<8>(); default: return emu::copies_wait<9>();")}


def unlike(data, want, flies=None):
    """Of a device (flies: None) the words in flight are left out"""
    if len(data) != 4 * len(want): return f"{len(data)} bytes, not {4 * len(want)}: {data[-150:]}"
    got = array.array("I", data); wrong = [i for i in range(len(want)) if got[i] != want[i] and (want[i] != FLIES or flies is not None and got[i] != flies)]
    if not wrong: return ""
    row = 4 + 8 * rules["SLOTS"]; look, word = divmod(wrong[0], row)
    return f"{len(wrong)} words unlike, first in case {look // 4} with waits {rules['make']()[look // 4][:2]}, look {look % 4} word {word}"


def settled(data, want): return array.array("I", [FLIES if w == FLIES else g for g, w in zip(array.array("I", data), want)]).tobytes()


def main():
    cases = rules["make"](); want, deeper = rules["rule"](cases), rules["rule"](cases, True); bad = []; flying = sum(w == FLIES for w in want)
    if sys.argv[1] == "cases": return pathlib.Path(sys.argv[2]).write_bytes(rules["packed"](cases))
    if sys.argv[1] == "judge":
        w = deeper if len(sys.argv) > 3 else want; data = pathlib.Path(sys.argv[2]).read_bytes(); print(hashlib.sha256(settled(data, w)).hexdigest(), f"{len(w) - flying:,} settled words, {flying:,} in flight"); sys.exit(unlike(data, w) or None)
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
    say("the rule", hashlib.sha256(want.tobytes()).hexdigest() == GB10, f"{len(want) - flying:,} settled words of the GB10, {flying:,} in flight")
    with tempfile.TemporaryDirectory(prefix="deep-waits-") as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        work = pathlib.Path(folder); (work / "cases.bin").write_bytes(rules["packed"](cases)); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}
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
        def words(path, order="legacy"):
            p = subprocess.run([path, work / "cases.bin"], capture_output=True, timeout=200, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.stdout if not p.returncode else p.stderr
        plain, races, control = pool.submit(program, 0), pool.submit(program, 1, "-DSETTLED", races=True), pool.submit(program, 2, "-DDEEPER"); faults = {n: pool.submit(program, 3 + i, fault=f) for i, (n, f) in enumerate(FAULTS.items())}
        for name, p, flies in (("without the race check", plain, PENDING), ("with it", races, FLIES)): u = [unlike(words(p.result(), o), want, flies) for o in ORDERS]; say(name, not any(u), next(filter(None, u), f"the words of the GB10, in {len(ORDERS)} orders of the lanes"))
        got = words(control.result()); say("one group deeper", not unlike(got, deeper, PENDING) and "words unlike" in unlike(got, want, PENDING), unlike(got, want, PENDING))
        for n, p in faults.items(): u = unlike(words(p.result()), want, PENDING); say(f"fault, {n}", "words unlike" in u, u or "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
