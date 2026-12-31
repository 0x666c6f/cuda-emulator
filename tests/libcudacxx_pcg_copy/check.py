# SPDX-License-Identifier: Apache-2.0
"""Verify CUDA 13.5 cuda::pcg64 constexpr/runtime parity and copy-state independence against GB10 job 775."""
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLDEN = HERE / "golden.txt"
SCHEDULES = ("legacy", "ascending", "descending", "interleaved:3")
TOTAL_WORDS = 64
CONSTEXPR_WORDS = 32


def load_golden():
    out = {}
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, count, digest = line.split()
        out[name] = (int(count), digest)
    return out


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_binary(exe: pathlib.Path, wrong_copy: bool = False):
    gold = load_golden()
    with tempfile.TemporaryDirectory(prefix="pcg-copy-run-") as td:
        for sched in SCHEDULES:
            out = pathlib.Path(td) / f"out_{sched.replace(':', '_')}.bin"
            env = dict(os.environ, CUDA_EMU_WARP_ORDER=sched)
            subprocess.run([str(exe), str(out)], env=env, check=True)
            raw = out.read_bytes()
            if len(raw) != TOTAL_WORDS * 8:
                sys.exit(f"{sched}: expected {TOTAL_WORDS * 8} bytes, got {len(raw)}")
            total_sha = sha256_bytes(raw)
            ce_sha = sha256_bytes(raw[: CONSTEXPR_WORDS * 8])
            cp_sha = sha256_bytes(raw[CONSTEXPR_WORDS * 8 :])
            if wrong_copy:
                if total_sha == gold["TOTAL"][1]:
                    sys.exit(f"{sched}: wrong-copy control unexpectedly matched GB10 golden")
                if total_sha != gold["WRONG_COPY"][1]:
                    sys.exit(f"{sched}: wrong-copy digest {total_sha} != {gold['WRONG_COPY'][1]}")
                if ce_sha != gold["constexpr_seq"][1] or cp_sha == gold["copy_assign_bounds"][1]:
                    sys.exit(f"{sched}: wrong-copy control did not isolate copy_assign_bounds")
            else:
                if total_sha != gold["TOTAL"][1]:
                    sys.exit(f"{sched}: GB10 job 775 mismatch {total_sha} != {gold['TOTAL'][1]}")
                if ce_sha != gold["constexpr_seq"][1]:
                    sys.exit(f"{sched}: constexpr_seq group mismatch")
                if cp_sha != gold["copy_assign_bounds"][1]:
                    sys.exit(f"{sched}: copy_assign_bounds group mismatch")


def check_installed(build_dir: pathlib.Path, libcudacxx: pathlib.Path):
    build_type = "Debug" if "CMAKE_BUILD_TYPE:STRING=Debug" in (build_dir / "CMakeCache.txt").read_text() else "Release"
    with tempfile.TemporaryDirectory(prefix="pcg-copy-installed-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "consumer-build"
        src.mkdir()

        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True)
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)

        shutil.copy2(HERE / "cases.h", src / "cases.h")
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(pcg_copy_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt pcg_copy_ok pcg_copy_wrong_state)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{libcudacxx.resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(pcg_copy_wrong_state PRIVATE CUDA_EMU_PCG_COPY_FAULT_WRONG_STATE)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(bld), "--parallel"], check=True)

        if str(ROOT) in (bld / "CMakeCache.txt").read_text():
            sys.exit("source tree leaked into installed consumer CMakeCache.txt")
        for exe in (bld / "pcg_copy_ok", bld / "pcg_copy_wrong_state"):
            ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, check=True).stdout
            if str(ROOT) in ldd or str(build_dir) in ldd:
                sys.exit(f"installed consumer links outside prefix: {ldd}")

        check_binary(bld / "pcg_copy_ok", wrong_copy=False)
        check_binary(bld / "pcg_copy_wrong_state", wrong_copy=True)
        print(f"PASS installed ({build_type}): 64/64 GB10 job 775 words exact across 4 schedules, wrong-copy control rejected")


def main():
    if sys.argv[1] == "--installed":
        check_installed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
    elif sys.argv[1] == "--wrong-state":
        check_binary(pathlib.Path(sys.argv[2]), wrong_copy=True)
        print("PASS wrong-copy control rejected strictly in copy_assign_bounds across 4 schedules")
    else:
        check_binary(pathlib.Path(sys.argv[1]), wrong_copy=False)
        print("PASS 64/64 GB10 job 775 words exact across 4 schedules")


if __name__ == "__main__":
    main()
