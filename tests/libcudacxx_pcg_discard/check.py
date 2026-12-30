# SPDX-License-Identifier: Apache-2.0
"""Verify CUDA 13.5 cuda::pcg64 large 64-bit discard and split-jump additivity against GB10 job 755."""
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
TOTAL_WORDS = 112
LARGE_DISCARD_WORDS = 96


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


def check_binary(exe: pathlib.Path, wrong_state: bool = False):
    gold = load_golden()
    with tempfile.TemporaryDirectory(prefix="pcg-discard-run-") as td:
        for sched in SCHEDULES:
            out = pathlib.Path(td) / f"out_{sched.replace(':', '_')}.bin"
            env = dict(os.environ, CUDA_EMU_WARP_ORDER=sched)
            subprocess.run([str(exe), str(out)], env=env, check=True)
            raw = out.read_bytes()
            if len(raw) != TOTAL_WORDS * 8:
                sys.exit(f"{sched}: expected {TOTAL_WORDS * 8} bytes, got {len(raw)}")
            total_sha = sha256_bytes(raw)
            ld_sha = sha256_bytes(raw[: LARGE_DISCARD_WORDS * 8])
            sj_sha = sha256_bytes(raw[LARGE_DISCARD_WORDS * 8 :])
            if wrong_state:
                if total_sha == gold["TOTAL"][1]:
                    sys.exit(f"{sched}: wrong-state control unexpectedly matched GB10 golden")
                if total_sha != gold["WRONG_STATE"][1]:
                    sys.exit(f"{sched}: wrong-state digest {total_sha} != {gold['WRONG_STATE'][1]}")
                if ld_sha == gold["large_discard"][1] or sj_sha == gold["split_jump"][1]:
                    sys.exit(f"{sched}: wrong-state control did not affect both groups")
            else:
                if total_sha != gold["TOTAL"][1]:
                    sys.exit(f"{sched}: GB10 job 755 mismatch {total_sha} != {gold['TOTAL'][1]}")
                if ld_sha != gold["large_discard"][1]:
                    sys.exit(f"{sched}: large_discard group mismatch")
                if sj_sha != gold["split_jump"][1]:
                    sys.exit(f"{sched}: split_jump group mismatch")


def check_installed(build_dir: pathlib.Path, libcudacxx: pathlib.Path):
    build_type = "Debug" if "CMAKE_BUILD_TYPE:STRING=Debug" in (build_dir / "CMakeCache.txt").read_text() else "Release"
    with tempfile.TemporaryDirectory(prefix="pcg-discard-installed-") as td:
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
            "project(pcg_discard_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "foreach(tgt pcg_discard_ok pcg_discard_wrong_state)\n"
            "  add_executable(${tgt} check.cpp)\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{libcudacxx.resolve()}")\n'
            "endforeach()\n"
            "target_compile_definitions(pcg_discard_wrong_state PRIVATE CUDA_EMU_PCG_DISCARD_FAULT_WRONG_STATE)\n"
        )
        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(bld), "--parallel"], check=True)

        if str(ROOT) in (bld / "CMakeCache.txt").read_text():
            sys.exit("source tree leaked into installed consumer CMakeCache.txt")
        for exe in (bld / "pcg_discard_ok", bld / "pcg_discard_wrong_state"):
            ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, check=True).stdout
            if str(ROOT) in ldd or str(build_dir) in ldd:
                sys.exit(f"installed consumer links outside prefix: {ldd}")

        check_binary(bld / "pcg_discard_ok", wrong_state=False)
        check_binary(bld / "pcg_discard_wrong_state", wrong_state=True)
        print(f"PASS installed ({build_type}): 112/112 GB10 job 755 words exact across 4 schedules, wrong-state control rejected")


def main():
    if sys.argv[1] == "--installed":
        check_installed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
    elif sys.argv[1] == "--wrong-state":
        check_binary(pathlib.Path(sys.argv[2]), wrong_state=True)
        print("PASS wrong-state control rejected across 4 schedules")
    else:
        check_binary(pathlib.Path(sys.argv[1]), wrong_state=False)
        print("PASS 112/112 GB10 job 755 words exact across 4 schedules")


if __name__ == "__main__":
    main()
