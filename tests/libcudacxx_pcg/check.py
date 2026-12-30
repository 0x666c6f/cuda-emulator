"""python3 -IB check.py PROGRAM ORDER...            compares CPU outputs bit-for-bit against GB10 golden.txt across warp schedules
python3 -IB check.py --refused CXX LIBCUDACXX     verifies missing PCG forms fail to compile
python3 -IB check.py --changed-seed CXX LIBCUDACXX compiles with CUDA_EMU_PCG_FAULT_CHANGED_SEED and verifies only explicit_seeds differs
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX installs package to a clean prefix and runs standalone find_package consumer"""
import concurrent.futures, hashlib, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-DCCCL_DISABLE_FP16_SUPPORT"]


def digests(stream):
    r = {}
    while head := stream.readline():
        name, n = head.decode().split()
        words = stream.read(8 * int(n))
        if len(words) != 8 * int(n):
            sys.exit(f"short read on {name}")
        r[name] = f"{n} {hashlib.sha256(words).hexdigest()}"
    return r


def compare_gb10(program, order):
    with subprocess.Popen(
        [program, "values"], stdout=subprocess.PIPE, env=dict(os.environ, CUDA_EMU_WARP_ORDER=order)
    ) as p:
        given = digests(p.stdout)
    if p.returncode != 0:
        sys.exit(f"{order}: values exited with {p.returncode}")
    want = {l.split()[2]: " ".join(l.split()[:2]) for l in (HERE / "golden.txt").read_text().splitlines()}
    if given.keys() != want.keys():
        sys.exit(f"case mismatch: {sorted(given.keys() ^ want.keys())}")
    return sorted(n for n in want if given[n] != want[n])


def run_orders(program, orders):
    for order in orders:
        bad = compare_gb10(program, order)
        if bad:
            sys.exit(f"{order}: differed from GB10 golden.txt in {bad}")
        p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"{order}: checks failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
        print(f"{order}: 7 cases (332 words) bit-exact with GB10; {p.stdout.strip()}")


def refused(cxx, root):
    head = '#include "cuda_builtins.h"\n#include <cuda/random>\n'
    jobs = [
        ("cuda::pcg32 absent in CUDA 13.5", head + "cuda::pcg32 f() { return {}; }\n", False),
        ("cuda::pcg32_engine absent in CUDA 13.5", head + "using T = cuda::pcg32_engine<1, 1>;\n", False),
        ("cuda::pcg64_fast absent in CUDA 13.5", head + "cuda::pcg64_fast f() { return {}; }\n", False),
        ("cuda::std::pcg64 absent (lives in cuda::)", head + "cuda::std::pcg64 f() { return {}; }\n", False),
        ("2-arg (seed, stream) ctor absent", head + "cuda::pcg64 f() { return cuda::pcg64(42ull, 7ull); }\n", False),
        ("set_stream() absent", head + "void f(cuda::pcg64& e) { e.set_stream(7ull); }\n", False),
        ("valid cuda::pcg64 baseline compiles", head + "uint64_t f() { cuda::pcg64 e(42ull); e.discard(5); return e(); }\n", True),
    ]

    def one(job):
        label, src, expect_ok = job
        p = subprocess.run(
            [cxx, *FLAGS, "-w", "-fsyntax-only", "-I", CORE, "-I", CORE / "include", "-isystem", root, "-x", "c++", "-"],
            input=src, env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True,
        )
        if (p.returncode == 0) != expect_ok:
            return f"{label}: expected ok={expect_ok}, got rc={p.returncode}\n{p.stderr[:1000]}"
        return None

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        bad = [b for b in pool.map(one, jobs) if b]
    if bad:
        sys.exit("\n".join(bad))
    print(f"{len(jobs)} compile probes passed (6 missing PCG forms rejected, 1 valid baseline compiled)")


def changed_seed(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "pcg_changed_seed"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_PCG_FAULT_CHANGED_SEED",
             "-I", CORE, "-I", CORE / "include", "-isystem", root,
             HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
             "-pthread", "-o", exe],
            check=True,
        )
        bad = compare_gb10(exe, "legacy")
        if bad != ["explicit_seeds"]:
            sys.exit(f"changed-seed control expected only ['explicit_seeds'] to differ, got {bad}")
        print(f"changed-seed control: caught in {bad} (other 6 cases unchanged)")


def installed(build_dir, root):
    build_dir = pathlib.Path(build_dir).resolve()
    repo_root = HERE.parents[1].resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_BUILD_TYPE:")), "Release")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "build"
        src.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(repo_root / "tools/check_core.py"), "--package", str(prefix)], check=True)
        shutil.copy2(HERE / "cases.h", src / "cases.h")
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(pcg_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt pcg_ok pcg_changed_seed)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(pcg_changed_seed PRIVATE CUDA_EMU_PCG_FAULT_CHANGED_SEED)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        # Ensure consumer build metadata does not reference the source tree.
        for meta in (bld / "CMakeCache.txt", bld / "CMakeFiles/pcg_ok.dir/link.txt"):
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        subprocess.run(["cmake", "--build", str(bld), "-j"], check=True, stdout=subprocess.DEVNULL)
        run_orders(str(bld / "pcg_ok"), ["legacy", "ascending", "descending", "interleaved:3"])
        bad = compare_gb10(str(bld / "pcg_changed_seed"), "legacy")
        if bad != ["explicit_seeds"]:
            sys.exit(f"installed changed-seed control expected only ['explicit_seeds'], got {bad}")
        print(f"installed {build_type} consumer: 7 GB10 job 391 cases bit-exact, changed-seed caught in {bad}, no source-tree links")


def main():
    if sys.argv[1] == "--refused":
        return refused(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--changed-seed":
        return changed_seed(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--installed":
        return installed(sys.argv[2], sys.argv[3])
    return run_orders(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
