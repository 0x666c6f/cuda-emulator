"""python3 -IB check.py PROGRAM ORDER...            runs cuda/std/__format_ exact output checks across warp schedules
python3 -IB check.py --refused CXX LIBCUDACXX     verifies absent headers and unsupported APIs fail to compile
python3 -IB check.py --fault CXX LIBCUDACXX       compiles with CUDA_EMU_FORMAT_FAULT_OUTPUT and verifies the fixture catches it
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX installs package to a clean prefix and runs standalone find_package consumer"""
import concurrent.futures, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
CORE = HERE.parents[1] / "emu"
FLAGS = ["-std=c++17", "-ffp-contract=off", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-DCCCL_DISABLE_FP16_SUPPORT"]


def run_orders(program, orders):
    for order in orders:
        p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"{order}: failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
        print(f"{order}: {p.stdout.strip()}")


def refused(cxx, root):
    head = '#include "cuda_builtins.h"\n#include <cuda/std/__format_>\n'
    jobs = [
        ("public <cuda/std/format> absent in CUDA 13.5", '#include "cuda_builtins.h"\n#include <cuda/std/format>\n', False),
        ("public <cuda/format> absent in CUDA 13.5", '#include "cuda_builtins.h"\n#include <cuda/format>\n', False),
        ("public <cuda/std/print> absent in CUDA 13.5", '#include "cuda_builtins.h"\n#include <cuda/std/print>\n', False),
        ("cuda::std::format absent (no cuda::std::string)", head + 'auto f() { return cuda::std::format("{}", 1); }\n', False),
        ("cuda::std::vformat absent", head + 'auto f(int x) { return cuda::std::vformat("{}", cuda::std::make_format_args(x)); }\n', False),
        ("cuda::std::runtime_format absent (named dynamic_format in CUDA 13.5)", head + 'void f(char* b, const char* s) { cuda::std::format_to(b, cuda::std::runtime_format(s), 1); }\n', False),
        ("unformattable user struct rejected", head + 'struct U { int x; }; void f(char* b, U u) { cuda::std::format_to(b, "{}", u); }\n', False),
        ("valid baseline compiles", head + 'void f(char* b) { cuda::std::format_to(b, "{}", 42); (void)cuda::std::formatted_size("{}", 42); }\n', True),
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
    print(f"{len(jobs)} compile probes passed (7 unsupported/absent forms rejected, 1 valid baseline compiled)")


def fault(cxx, root):
    with tempfile.TemporaryDirectory() as tmp:
        exe = pathlib.Path(tmp) / "format_fault"
        subprocess.run(
            [cxx, *FLAGS, "-w", "-O2", "-DCUDA_EMU_FORMAT_FAULT_OUTPUT",
             "-I", CORE, "-I", CORE / "include", "-isystem", root,
             HERE / "check.cpp", CORE / "cuda_emu.cpp", CORE / "api.cpp",
             "-pthread", "-o", exe],
            check=True,
        )
        p = subprocess.run([exe], capture_output=True, text=True)
        if p.returncode == 0 or "mismatch in int_default" not in p.stderr:
            sys.exit(f"output mismatch fault was not caught: rc={p.returncode}\n{p.stdout}\n{p.stderr}")
        print(f"output mismatch fault control: caught ({p.stderr.strip()})")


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
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "fp_stub.cpp").write_text(
            '#include "cuda_builtins.h"\n'
            '#include <cuda/std/__format_>\n'
            'int main() { char buf[32] = {}; (void)cuda::std::format_to(buf, "{}", 1.5f); return 0; }\n'
        )
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(format_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt format_ok format_fault)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(format_fault PRIVATE CUDA_EMU_FORMAT_FAULT_OUTPUT)\n"
            "add_executable(format_fp_stub fp_stub.cpp)\n"
            "target_link_libraries(format_fp_stub PRIVATE cuda_emulator::cuda_emulator)\n"
            "target_compile_definitions(format_fp_stub PRIVATE CCCL_DISABLE_FP16_SUPPORT CCCL_ENABLE_ASSERTIONS)\n"
            f'target_include_directories(format_fp_stub SYSTEM PRIVATE "{pathlib.Path(root).resolve()}")\n'
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True, stdout=subprocess.DEVNULL,
        )
        for meta in (bld / "CMakeCache.txt", bld / "CMakeFiles/format_ok.dir/link.txt"):
            if meta.is_file() and str(repo_root) in meta.read_text():
                sys.exit(f"installed consumer referenced source tree in {meta.name}")
        subprocess.run(["cmake", "--build", str(bld), "-j"], check=True, stdout=subprocess.DEVNULL)

        # Verify exact output across all 4 warp schedules from installed consumer
        run_orders(str(bld / "format_ok"), ["legacy", "ascending", "descending", "interleaved:3"])

        # Verify faulty-format control is caught from installed consumer
        p = subprocess.run([str(bld / "format_fault")], capture_output=True, text=True)
        if p.returncode == 0 or "mismatch in int_default" not in p.stderr:
            sys.exit(f"installed faulty-format control not caught: rc={p.returncode}\n{p.stderr}")

        # Verify public format/print headers remain unavailable against the installed prefix
        inc = prefix / "include/cuda-emulator"
        for hdr in ("cuda/std/format", "cuda/format", "cuda/std/print"):
            q = subprocess.run(
                [cxx, *FLAGS, "-w", "-fsyntax-only", "-I", str(inc), "-I", str(inc / "include"), "-isystem", str(root), "-x", "c++", "-"],
                input=f'#include "cuda_builtins.h"\n#include <{hdr}>\n',
                env=dict(os.environ, LC_ALL="C"), capture_output=True, text=True,
            )
            if q.returncode == 0:
                sys.exit(f"installed {build_type} consumer unexpectedly compiled <{hdr}>")

        # Verify unsupported floating-point formatter traps with CCCL_ENABLE_ASSERTIONS
        p_fp = subprocess.run([str(bld / "format_fp_stub")], capture_output=True, text=True)
        if p_fp.returncode == 0 or "not implemented" not in p_fp.stderr:
            sys.exit(f"installed fp formatter stub did not trap as expected: rc={p_fp.returncode}\n{p_fp.stderr}")

        print(f"installed {build_type} consumer: exact outputs passed, public format/print headers unavailable, fp formatter stub trapped, faulty-format caught, no source-tree links")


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
