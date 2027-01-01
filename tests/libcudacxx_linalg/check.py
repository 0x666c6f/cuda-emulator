"""python3 -IB check.py PROGRAM ORDER...            compares CPU outputs bit-for-bit against GB10 golden.txt across warp schedules
python3 -IB check.py --refused CXX LIBCUDACXX     verifies unsupported forms and absent C++26 BLAS algorithms fail to compile
python3 -IB check.py --fault CXX LIBCUDACXX       compiles with CUDA_EMU_LINALG_FAULT_CONJ and verifies only conjugated_vectors differs
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX installs package to a clean prefix and runs standalone find_package consumer + wrong-stride control"""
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
            sys.exit(f"{order}: checks failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
        print(f"{order}: 4 cases (95 words) bit-exact with GB10; {p.stdout.strip()}")


def refused(cxx, root):
    head = '#include "cuda_builtins.h"\n#include <cuda/std/complex>\n#include <cuda/std/linalg>\n#include <cuda/std/mdspan>\nnamespace linalg = cuda::std::linalg;\n'
    jobs = [
        ("absent <cuda/linalg> header", '#include "cuda_builtins.h"\n#include <cuda/linalg>\n', False),
        ("transposed on rank-1 vector rejected", head + "auto f(float* p) { return linalg::transposed(cuda::std::mdspan<float, cuda::std::extents<int, 4>>(p)); }\n", False),
        ("transposed on rank-3 tensor rejected", head + "auto f(float* p) { return linalg::transposed(cuda::std::mdspan<float, cuda::std::extents<int, 2, 2, 2>>(p)); }\n", False),
        ("transposed on layout_transpose broken in CUDA 13.5", head + "auto f(int* p) { cuda::std::layout_right::mapping<cuda::std::extents<int, 2, 3>> r; linalg::layout_transpose<cuda::std::layout_right>::mapping<cuda::std::extents<int, 3, 2>> m(r); return linalg::transposed(cuda::std::mdspan<int, cuda::std::extents<int, 3, 2>, linalg::layout_transpose<cuda::std::layout_right>>(p, m)); }\n", False),
        ("mutating through scaled rejected", head + "void f(float* p) { auto s = linalg::scaled(2.0f, cuda::std::mdspan<float, cuda::std::extents<int, 4>>(p)); s(0) = 1.0f; }\n", False),
        ("taking address through complex conjugated rejected", head + "auto f(cuda::std::complex<float>* p) { auto c = linalg::conjugated(cuda::std::mdspan<cuda::std::complex<float>, cuda::std::extents<int, 4>>(p)); return &c(0); }\n", False),
        ("absent C++26 BLAS: dot", head + "auto f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 4>> v(p); return linalg::dot(v, v); }\n", False),
        ("absent C++26 BLAS: scale", head + "void f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 4>> v(p); linalg::scale(2.0f, v); }\n", False),
        ("absent C++26 BLAS: add", head + "void f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 4>> v(p); linalg::add(v, v, v); }\n", False),
        ("absent C++26 BLAS: matrix_vector_product", head + "void f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 2, 2>> A(p); cuda::std::mdspan<float, cuda::std::extents<int, 2>> x(p); linalg::matrix_vector_product(A, x, x); }\n", False),
        ("absent C++26 BLAS: matrix_product", head + "void f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 2, 2>> A(p); linalg::matrix_product(A, A, A); }\n", False),
        ("absent C++26 BLAS: vector_two_norm", head + "auto f(float* p) { cuda::std::mdspan<float, cuda::std::extents<int, 4>> v(p); return linalg::vector_two_norm(v); }\n", False),
        ("valid baseline compiles", head + "auto f(float* p) { return linalg::scaled(2.0f, cuda::std::mdspan<float, cuda::std::extents<int, 4>>(p)); }\n", True),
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
    print(f"{len(jobs)} compile probes passed (12 unsupported/absent forms rejected, 1 valid baseline compiled)")


def fault(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "linalg_fault"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_LINALG_FAULT_CONJ",
             "-I", CORE, "-I", CORE / "include", "-isystem", root,
             HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
             "-pthread", "-o", exe],
            check=True,
        )
        bad = compare_gb10(exe, "legacy")
        if bad != ["conjugated_vectors"]:
            sys.exit(f"conjugation fault expected only ['conjugated_vectors'] to differ, got {bad}")
        print(f"conjugation fault control: caught in {bad} (other 3 cases unchanged)")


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
            "project(linalg_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt linalg_ok linalg_conj_fault linalg_wrong_stride)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(linalg_conj_fault PRIVATE CUDA_EMU_LINALG_FAULT_CONJ)\n"
            "target_compile_definitions(linalg_wrong_stride PRIVATE CUDA_EMU_LINALG_FAULT_WRONG_STRIDE)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        for meta in (bld / "CMakeCache.txt", bld / "CMakeFiles/linalg_ok.dir/link.txt"):
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        subprocess.run(["cmake", "--build", str(bld), "-j"], check=True, stdout=subprocess.DEVNULL)
        run_orders(str(bld / "linalg_ok"), ["legacy", "ascending", "descending", "interleaved:3"])
        bad_conj = compare_gb10(str(bld / "linalg_conj_fault"), "legacy")
        if bad_conj != ["conjugated_vectors"]:
            sys.exit(f"installed conjugation control expected only ['conjugated_vectors'], got {bad_conj}")
        bad_stride = compare_gb10(str(bld / "linalg_wrong_stride"), "legacy")
        if bad_stride != ["transposed_matrices"]:
            sys.exit(f"installed wrong-stride control expected only ['transposed_matrices'], got {bad_stride}")
        print(f"installed {build_type} consumer: 4 GB10 job 406 cases (95 words) bit-exact, conjugation caught in {bad_conj}, wrong-stride caught in {bad_stride}, no source-tree links")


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
