"""python3 -IB check.py PROGRAM half|bf16      compares the program's answers with those of a GB10 in golden_half.txt or golden_bf16.txt
python3 -IB check.py --switches CXX        what CUDA_EMU_ENABLE_HALF_CLASSES changes and leaves alone, and that wrong members are noticed
python3 -IB check.py --freeze OUTPUT       prints golden_half.txt or golden_bf16.txt from the output of a run on the GPU

They have a SHA-256 for each case of calls.h, of the answers for 65,536 inputs."""
import concurrent.futures, hashlib, os, pathlib, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
COUNT, CASES = 65536, 53
ON = "-DCUDA_EMU_ENABLE_HALF_CLASSES"


def digests(out):
    at, r = 0, {}
    while at < len(out):
        end = out.index(b"\n", at); words = out[end + 1:end + 1 + 8 * COUNT]
        if len(words) != 8 * COUNT: sys.exit("the output ends early")
        r[out[at:end].decode()] = hashlib.sha256(words).hexdigest(); at = end + 1 + 8 * COUNT
    return r


def wrong(program, kind):
    """The cases that differ from the GPU's. char has a sign on x86-64 and none on Arm, where the GPU's answers are from, so it is held to the one of the two that it is."""
    given = digests(subprocess.run([program, str(COUNT)], stdout=subprocess.PIPE, check=True, timeout=60).stdout)
    want = dict(reversed(l.split()) for l in (HERE / f"golden_{kind}.txt").read_text().splitlines())
    if len(given) != CASES or given.keys() != want.keys(): sys.exit(f"not the same cases: {sorted(given.keys() ^ want.keys())}")
    if want["to_char"] != want["to_uchar"] or want["to_schar"] == want["to_uchar"]: sys.exit("the GPU's answers are not from Arm")
    if os.uname().machine in ("x86_64", "AMD64"): want["to_char"] = want["to_schar"]
    return sorted(n for n in want if given[n] != want[n])


def switches(cxx, tmp):
    flags = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init"]
    env = dict(os.environ, LC_ALL="C")

    def compiles(want, source, *on):
        """want: None, or a part of the error"""
        p = subprocess.run([*flags, *on, "-I", CORE, "-I", CORE / "include", "-fsyntax-only", "-x", "c++", "-"], input=source, env=env, capture_output=True, text=True)
        if (p.returncode == 0) != (want is None) or want and want not in p.stderr: return f"not as expected with {on}:\n{source}\n{p.stderr[:1500]}"

    fp16, both = "#include <cuda_fp16.h>\n", "#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"
    kernel = "half f(half a, float s) { half b = s; b *= a; return b + half(0.5f); }\nfloat g(half2 p) { return p.x + __hadd2(p, p).y; }\n"
    plain = "half f() { half h{0x3C00}; return {h.code}; }\n"
    headers = "".join(f"#include <{h}>\n" for h in ("cuda_fp8.h", "cuda_fp6.h", "cuda_fp4.h", "cuda_builtins.h", "half.h", "cuda_bf16.h", "launch_ex.h"))
    all_of_it = [
        ("conversion from", fp16 + kernel), (None, fp16 + kernel, ON), (None, fp16 + plain), (None, headers), (None, headers, ON), (None, "#include <cuda_bf16.h>\n" + kernel, ON),
        (None, '#include "half.h"\n' + kernel, ON), ("narrowing conversion", fp16 + "half f(int i) { return half{uint16_t(i), 1}.code ? half{i} : half(); }\n"),
        # as with nvcc: which + is meant is not clear, and one type turns into the other only when asked by name
        ("ambiguous overload", fp16 + "float f(half a, float s) { return a + s; }\n", ON), ("could not convert", both + "half f(__nv_bfloat16 v) { return v; }\n", ON),
        ("could not convert", both + "__nv_bfloat16 f(__half v) { return v; }\n", ON), (None, both + "half f(__nv_bfloat16 v) { return half(v); }\n__nv_bfloat16 g(nv_half v) { return nv_bfloat16(v); }\n", ON)]

    def fault(at, kind, name, old, new, *cases):
        core = tmp / str(at); shutil.copytree(CORE, core)
        text = (core / name).read_text()
        if text.count(old) != 1: return f"{old} is {text.count(old)} times in {name}"
        (core / name).write_text(text.replace(old, new))
        subprocess.run([*flags, "-w", "-O1", ON, *(["-DTEST_BF16"] if kind == "bf16" else []), "-I", core, "-I", core / "include", HERE / "check.cpp", core / "cuda_emu.cpp", core / "api.cpp", "-pthread", "-o", core / "check"], check=True)
        found = wrong(core / "check", kind)
        if found != sorted(cases): return f"{old} as {new}: {found} differ, not {sorted(cases)}"

    faults = [("half", "half.h", "if (sizeof v != 8) return", "if (sizeof v == 4) return", "made_other"),
              ("bf16", "fp16_class.h", "T::T(long v) : code(__ll2##name##_rn(v).code)", "T::T(long v) : code(__int2##name##_rn(int(v)).code)", "made_long"),
              ("half", "fp16_class.h", "return code & 0x7FFF;", "return code;", "to_bool"),
              ("bf16", "fp16_class.h", "T::operator unsigned long() const { return __##name##2ull_rz(*this); }", "T::operator unsigned long() const { return __##name##2ll_rz(*this); }", "to_ulong"),
              ("half", "fp16_class.h", "T2& operator=(const T2##_raw& r) { return x.code = r.x, y.code = r.y, *this; }", "T2& operator=(const T2##_raw& r) { return x.code = r.x, *this; }", "pair_given_raw")]
    with concurrent.futures.ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [pool.submit(compiles, *a) for a in all_of_it] + [pool.submit(fault, i, *f) for i, f in enumerate(faults)]
        if bad := [j.result() for j in jobs if j.result()]: sys.exit("\n".join(bad))
    print(f"{len(all_of_it)} sources compile or not as they should, {len(faults)} faults noticed")


def main():
    if sys.argv[1] == "--freeze":
        for name, digest in digests(pathlib.Path(sys.argv[2]).read_bytes()).items(): print(digest, name)
        return 0
    if sys.argv[1] == "--switches":
        with tempfile.TemporaryDirectory() as tmp: switches(sys.argv[2], pathlib.Path(tmp))
        return 0
    bad = wrong(sys.argv[1], sys.argv[2]); print(*bad, f"{CASES} cases with {COUNT:,} inputs each, {len(bad)} not as on the GPU", sep="\n")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
