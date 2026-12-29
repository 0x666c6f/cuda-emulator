"""python3 -IB check.py PROGRAM                       compares the program's answers with those of a GB10 in golden.txt
python3 -IB check.py --header CXX                 the header that the emulator puts in front of libcu++, without a toolkit
python3 -IB check.py --compile CXX LIBCUDACXX     every public header of that libcu++ compiles behind the emulator's
python3 -IB check.py --freeze OUTPUT              prints golden.txt from the output of a run on the GPU

golden.txt has a SHA-256 for each case of cases.h, of the answers for 65,536 inputs."""
import concurrent.futures, hashlib, os, pathlib, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
COUNT, CASES = 65536, 65


def digests(out):
    at, r = 0, {}
    while at < len(out):
        end = out.index(b"\n", at); words = out[end + 1:end + 1 + 8 * COUNT]
        if len(words) != 8 * COUNT: sys.exit("the output ends early")
        r[out[at:end].decode()] = hashlib.sha256(words).hexdigest(); at = end + 1 + 8 * COUNT
    return r


def compiles(cxx, source, *paths):
    flags = [cxx, "-std=c++17", "-w", "-fsyntax-only", "-ffp-contract=off", "-I", CORE, "-I", CORE / "include", *(x for p in paths for x in ("-I", p)), "-x", "c++", "-"]
    p = subprocess.run(flags, input=source, env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True)
    return None if p.returncode == 0 else next((l for l in p.stderr.splitlines() if "error" in l), p.stderr[:300])


def header(cxx):
    """A libcu++ of one header stands in for the real one: it has the lines of compiler.h that matter."""
    ours = "#include <cuda/std/__cccl/compiler.h>\n"
    theirs = "#ifndef __CUDA_ARCH__\n#define _CCCL_HOST_COMPILATION() 1\n#else\n#define _CCCL_HOST_COMPILATION() 0\n#endif\n#define THEIRS 1\n"
    host = "static_assert(THEIRS && _CCCL_HOST_COMPILATION() == %d);\n"
    with tempfile.TemporaryDirectory() as tmp:
        f = pathlib.Path(tmp) / "cuda/std/__cccl/compiler.h"; f.parent.mkdir(parents=True); f.write_text(theirs)
        got = [compiles(cxx, '#include "cuda_builtins.h"\n' + ours + host % 1, tmp), compiles(cxx, ours + '#include "cuda_builtins.h"\n' + host % 1, tmp),
               compiles(cxx, "#define __CUDACC__\n#define __CUDA_ARCH__ 1210\n" + ours + host % 0, tmp)]
        none = compiles(cxx, ours)
    if any(got) or "libcu++ is not on the include path" not in (none or ""): sys.exit(f"not as expected: {got} {none}")
    print("the host functions of libcu++ are there in either order, nvcc is left alone, and without a libcu++ the message says so")


def public(cxx, root):
    root = pathlib.Path(root); names = [f"cuda/{p.name}" for p in (root / "cuda").iterdir() if p.is_file() and p.name[0] != "_" and "." not in p.name]
    names += [f"cuda/std/{p.name}" for p in (root / "cuda/std").iterdir() if p.is_file() and p.name[0] != "_" and "." not in p.name]
    if len(names) < 60: sys.exit(f"{len(names)} headers: this is no libcu++")
    source = '#define CUDA_EMU_ENABLE_VECTORS\n#include "cuda_builtins.h"\n#include <%s>\n'
    with concurrent.futures.ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool: bad = [f"{n}: {e}" for n, e in zip(names, pool.map(lambda n: compiles(cxx, source % n, root), names)) if e]
    print(*bad, f"{len(names)} public headers, {len(bad)} do not compile", sep="\n")
    return bool(bad)


def main():
    if sys.argv[1] == "--header": return header(sys.argv[2])
    if sys.argv[1] == "--compile": return public(*sys.argv[2:])
    if sys.argv[1] == "--freeze":
        for name, digest in digests(pathlib.Path(sys.argv[2]).read_bytes()).items(): print(digest, name)
        return 0
    given = digests(subprocess.run([sys.argv[1], str(COUNT)], stdout=subprocess.PIPE, check=True, timeout=60).stdout)
    want = dict(reversed(l.split()) for l in (HERE / "golden.txt").read_text().splitlines())
    if len(want) != CASES or given.keys() != want.keys(): sys.exit(f"not the same cases: {sorted(given.keys() ^ want.keys())}")
    bad = sorted(n for n in want if given[n] != want[n]); print(*bad, f"{CASES} cases with {COUNT:,} inputs each, {len(bad)} not as on the GPU", sep="\n")
    return bool(bad)


if __name__ == "__main__": sys.exit(main())
