"""python3 -IB check.py PROGRAM ORDER...            compares CPU outputs bit-for-bit against GB10 golden.txt across warp schedules
python3 -IB check.py --refused CXX LIBCUDACXX     verifies unsupported forms fail to compile with g++
python3 -IB check.py --fault CXX LIBCUDACXX       compiles with CUDA_EMU_SIMD_FAULT_LANE and verifies only lane_order_and_memory differs
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX installs package to a clean prefix and runs standalone find_package consumer"""
import concurrent.futures, hashlib, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-DCCCL_DISABLE_FP16_SUPPORT", "-DCUDA_EMU_ENABLE_VECTORS"]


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
            sys.exit(f"{order}: failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
        print(f"{order}: 4 cases (134 words) bit-exact with GB10; {p.stdout.strip()}")


def refused_against(cxx, inc_base, root):
    head = '#include "cuda_builtins.h"\n#include <cuda/std/__simd_>\nnamespace simd = cuda::std::simd;\n'
    jobs = [
        ("public <cuda/std/simd> absent in CUDA 13.5", '#include "cuda_builtins.h"\n#include <cuda/std/simd>\n', False),
        ("bool not vectorizable", head + "simd::vec<bool, 4> f() { return {}; }\n", False),
        ("const int not vectorizable", head + "simd::vec<const int, 4> f() { return {}; }\n", False),
        ("volatile int not vectorizable", head + "simd::vec<volatile int, 4> f() { return {}; }\n", False),
        ("zero width rejected", head + "simd::vec<int, 0> f() { return {}; }\n", False),
        ("negative width rejected", head + "simd::vec<int, -1> f() { return {}; }\n", False),
        ("user struct not vectorizable", head + "struct S { int x; }; simd::vec<S, 4> f() { return {}; }\n", False),
        ("rebind_t to bool rejected", head + "using T = simd::rebind_t<bool, simd::vec<int, 4>>;\n", False),
        ("mismatched mask width in select", head + "auto f(simd::mask<int, 2> m, simd::vec<int, 4> a, simd::vec<int, 4> b) { return simd::select(m, a, b); }\n", False),
        ("narrowing implicit conversion rejected", head + "simd::vec<int, 4> f(simd::vec<double, 4> d) { return d; }\n", False),
        ("valid fixed_size baseline compiles", head + "simd::vec<int, 4> f(simd::vec<int, 4> a, simd::vec<int, 4> b) { return a + b; }\n", True),
    ]

    def one(job):
        label, src, expect_ok = job
        p = subprocess.run(
            [cxx, *FLAGS, "-w", "-fsyntax-only", "-I", str(inc_base), "-I", str(inc_base / "include"), "-isystem", str(root), "-x", "c++", "-"],
            input=src, env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True,
        )
        if (p.returncode == 0) != expect_ok:
            return f"{label}: expected ok={expect_ok}, got rc={p.returncode}\n{p.stderr[:1000]}"
        return None

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        bad = [b for b in pool.map(one, jobs) if b]
    if bad:
        sys.exit("\n".join(bad))
    print(f"{len(jobs)} compile probes passed (10 unsupported forms rejected, 1 valid baseline compiled)")


def refused(cxx, root):
    return refused_against(cxx, CORE, root)


def fault(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "simd_fault"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_SIMD_FAULT_LANE",
             "-I", CORE, "-I", CORE / "include", "-isystem", root,
             HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
             "-pthread", "-o", exe],
            check=True,
        )
        bad = compare_gb10(exe, "legacy")
        if bad != ["lane_order_and_memory"]:
            sys.exit(f"swapped-lane control expected only ['lane_order_and_memory'] to differ, got {bad}")
        print(f"swapped-lane fault control: caught in {bad} (other 3 cases unchanged)")


def installed(build_dir, root):
    build_dir = pathlib.Path(build_dir).resolve()
    repo_root = HERE.parents[1].resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_BUILD_TYPE:")), "Release")
    cxx = next((l.split("=", 1)[1].strip() for l in cache.splitlines() if l.startswith("CMAKE_CXX_COMPILER:")), "g++")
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
            "project(simd_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt simd_ok simd_fault)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(simd_fault PRIVATE CUDA_EMU_SIMD_FAULT_LANE)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        for meta in (bld / "CMakeCache.txt", bld / "CMakeFiles/simd_ok.dir/link.txt"):
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        subprocess.run(["cmake", "--build", str(bld), "-j"], check=True, stdout=subprocess.DEVNULL)

        run_orders(str(bld / "simd_ok"), ["legacy", "ascending", "descending", "interleaved:3"])
        bad = compare_gb10(str(bld / "simd_fault"), "legacy")
        if bad != ["lane_order_and_memory"]:
            sys.exit(f"installed swapped-lane control expected only ['lane_order_and_memory'], got {bad}")

        refused_against(cxx, prefix / "include/cuda-emulator", root)
        print(f"installed {build_type} consumer: 4 GB10 job 442 cases bit-exact, 10 unsupported forms rejected, swapped-lane caught in {bad}, no source-tree links")


def main():
    if sys.argv[1] == "--refused":
        return refused(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--fault":
        return fault(sys.argv[2], sys.argv[3])
    if sys.argv[1] == "--installed":
        return installed(sys.argv[2], sys.argv[3])
    return run_orders(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
