# SPDX-License-Identifier: Apache-2.0
"""Standalone GB10 job 480 replay and relocated installed-consumer checks for cuda::memcpy_async with cuda::barrier.

python3 -IB check.py --gb10 PROGRAM ORDER...         replays all 6 job 480 cases (408 words) against golden.txt across warp schedules
python3 -IB check.py --guards PROGRAM ORDER...       verifies deferred completion and intact guard bytes across warp schedules
python3 -IB check.py --wrong-guard PROGRAM ORDER...  verifies 1-bit trailing guard corruption is caught strictly in ['implicit_scopes_and_zero']
python3 -IB check.py --early-fault PROGRAM ORDER...  verifies early-completion control is rejected across warp schedules
python3 -IB check.py --installed BUILD_DIR LIBCUDACXX CXX  installs package to a temp prefix and replays all checks with 0 source-tree leaks
"""
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1].resolve()
GOLDEN = HERE / "golden.txt"
OVERLAY = HERE / "overlay"
SCHEDULES = ("legacy", "ascending", "descending", "interleaved:3")


def load_golden():
    cases = []
    for line in GOLDEN.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        count, digest, name = line.split()
        cases.append((name, int(count), digest))
    return cases


def parse_stream(raw: bytes, expected_cases):
    pos = 0
    mismatches = []
    total_words = 0
    for exp_name, exp_count, exp_sha in expected_cases:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            sys.exit(f"truncated header before {exp_name}")
        hdr = raw[pos:nl].decode("ascii").split()
        if len(hdr) != 2 or hdr[0] != exp_name or int(hdr[1]) != exp_count:
            sys.exit(f"unexpected header {hdr!r}, expected {[exp_name, str(exp_count)]!r}")
        pos = nl + 1
        nbytes = exp_count * 8
        payload = raw[pos : pos + nbytes]
        if len(payload) != nbytes:
            sys.exit(f"{exp_name}: expected {nbytes} bytes, got {len(payload)}")
        pos += nbytes
        total_words += exp_count
        got_sha = hashlib.sha256(payload).hexdigest()
        if got_sha != exp_sha:
            mismatches.append(exp_name)
    if pos != len(raw):
        sys.exit(f"trailing bytes in output stream: {len(raw) - pos}")
    if total_words != 408:
        sys.exit(f"expected 408 total words, got {total_words}")
    return mismatches


def compare_golden(program: str, order: str):
    expected = load_golden()
    p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True)
    if p.returncode != 0:
        sys.exit(f"{order}: {program} failed ({p.returncode})\n{p.stderr.decode('utf-8', 'replace')}")
    return parse_stream(p.stdout, expected)


def gb10_replay(program: str, orders):
    for order in orders:
        bad = compare_golden(program, order)
        if bad:
            sys.exit(f"GB10 job 480 replay mismatch under {order}: {bad}")
    print(f"PASS GB10 job 480 replay: 6 cases (408 words) bit-exact across {list(orders)}")


def run_guards(program: str, orders):
    for order in orders:
        p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit(f"{order}: guards check failed ({p.returncode})\n{p.stdout}\n{p.stderr}")
    print(f"PASS deferred completion & intact guard bytes across {list(orders)}")


def run_wrong_guard(program: str, orders):
    for order in orders:
        bad = compare_golden(program, order)
        if bad != ["implicit_scopes_and_zero"]:
            sys.exit(f"{order}: wrong-guard control expected ['implicit_scopes_and_zero'], got {bad}")
    print(f"PASS wrong-guard control caught strictly in ['implicit_scopes_and_zero'] across {list(orders)}")


def run_early_fault(program: str, orders):
    for order in orders:
        p = subprocess.run([program], env=dict(os.environ, CUDA_EMU_WARP_ORDER=order), capture_output=True, text=True)
        if p.returncode == 0 or "early completion detected" not in p.stderr:
            sys.exit(f"{order}: early-completion control did not fail as expected (rc={p.returncode})\n{p.stdout}\n{p.stderr}")
    print(f"PASS early-completion control rejected across {list(orders)}")


def check_installed(build_dir: pathlib.Path, libcudacxx: pathlib.Path, cxx: str):
    build_dir = build_dir.resolve()
    libcudacxx = libcudacxx.resolve()
    cache = (build_dir / "CMakeCache.txt").read_text()
    build_type = "Debug" if "CMAKE_BUILD_TYPE:STRING=Debug" in cache else "Release"

    with tempfile.TemporaryDirectory(prefix="lcx-ma-barrier-installed-") as td:
        tmp = pathlib.Path(td)
        prefix = tmp / "install"
        src = tmp / "consumer"
        bld = tmp / "consumer-build"
        src.mkdir()

        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, "-IB", str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)

        for name in ("gb10_cases.h", "gb10_check.cpp", "check.cpp"):
            shutil.copy2(HERE / name, src / name)
        shutil.copytree(OVERLAY, src / "overlay")

        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(lcx_ma_barrier_installed_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "add_executable(ma_gb10 gb10_check.cpp)\n"
            "add_executable(ma_wrong_guard gb10_check.cpp)\n"
            "add_executable(ma_guards check.cpp)\n"
            "add_executable(ma_early_fault check.cpp)\n"
            "foreach(tgt ma_gb10 ma_wrong_guard ma_guards ma_early_fault)\n"
            "  target_include_directories(${tgt} BEFORE PRIVATE \"${CMAKE_CURRENT_SOURCE_DIR}/overlay\")\n"
            "  target_link_libraries(${tgt} PRIVATE cuda_emulator::cuda_emulator)\n"
            "  set_target_properties(${tgt} PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)\n"
            "  target_compile_definitions(${tgt} PRIVATE CCCL_DISABLE_FP16_SUPPORT)\n"
            f'  target_include_directories(${{tgt}} SYSTEM PRIVATE "{libcudacxx}")\n'
            "endforeach()\n"
            "target_compile_definitions(ma_wrong_guard PRIVATE CUDA_EMU_FAULT_WRONG_GUARD)\n"
            "target_compile_definitions(ma_early_fault PRIVATE CUDA_EMU_FAULT_MEMCPY_ASYNC_EARLY)\n"
        )

        subprocess.run(
            ["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_BUILD_TYPE={build_type}", f"-DCMAKE_PREFIX_PATH={prefix}"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(["cmake", "--build", str(bld), "--parallel"], check=True, stdout=subprocess.DEVNULL)

        if str(ROOT) in (bld / "CMakeCache.txt").read_text():
            sys.exit("source tree leaked into installed consumer CMakeCache.txt")
        for exe in (bld / "ma_gb10", bld / "ma_wrong_guard", bld / "ma_guards", bld / "ma_early_fault"):
            ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, check=True).stdout
            if str(ROOT) in ldd or str(build_dir) in ldd:
                sys.exit(f"installed consumer links outside prefix: {ldd}")

        inc_root = prefix / "include" / "cuda-emulator"
        hdr = subprocess.run(
            [
                cxx, "-std=c++17", "-fsyntax-only", "-H",
                "-I", str(src / "overlay"),
                "-I", str(inc_root),
                "-I", str(inc_root / "include"),
                "-isystem", str(libcudacxx),
                "-DCCCL_DISABLE_FP16_SUPPORT",
                str(src / "gb10_check.cpp"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        leaks = [l for l in hdr.stderr.splitlines() if l.startswith(".") and str(ROOT) in l]
        if leaks:
            sys.exit("source-tree headers leaked into relocated compile:\n" + "\n".join(leaks[:5]))

        gb10_replay(str(bld / "ma_gb10"), SCHEDULES)
        run_guards(str(bld / "ma_guards"), SCHEDULES)
        run_wrong_guard(str(bld / "ma_wrong_guard"), SCHEDULES)
        run_early_fault(str(bld / "ma_early_fault"), SCHEDULES)
        print(
            f"PASS installed ({build_type}): job 480 (6 cases, 408 words) bit-exact across 4 schedules, "
            "intact guards, wrong-guard and early-completion controls rejected, 0 source-tree leaks"
        )


def main():
    mode = sys.argv[1]
    if mode == "--gb10":
        gb10_replay(sys.argv[2], sys.argv[3:] or SCHEDULES)
    elif mode == "--guards":
        run_guards(sys.argv[2], sys.argv[3:] or SCHEDULES)
    elif mode == "--wrong-guard":
        run_wrong_guard(sys.argv[2], sys.argv[3:] or SCHEDULES)
    elif mode == "--early-fault":
        run_early_fault(sys.argv[2], sys.argv[3:] or SCHEDULES)
    elif mode == "--installed":
        check_installed(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4])
    else:
        sys.exit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
