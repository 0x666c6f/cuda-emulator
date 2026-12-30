# SPDX-License-Identifier: Apache-2.0
"""Verify driver-580 attribute-17 rejection from a relocated isolated installed package
consumer in matching Release/Debug mode, including post-rejection ordinary cluster
launches and a negative control that incorrectly accepts attribute 17."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET_LINE = '      case cudaLaunchAttributePortableClusterSizeMode:\n        stop('


def detect_build_type(build_dir: Path, explicit: str) -> str:
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:"):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    return "Release"


def build_and_run(prefix: Path, work: Path, name: str, launches_txt: Path, build_type: str):
    src = work / f"src-{name}"
    bld = work / f"bld-{name}"
    run_dir = work / f"run-{name}"
    src.mkdir()
    run_dir.mkdir()
    shutil.copy2(HERE / "consumer.cpp", src / "consumer.cpp")
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f"project(cluster_mode_{name} LANGUAGES CXX)\n"
        "find_package(cuda_emulator 0.2 REQUIRED)\n"
        f"add_executable(cluster_mode_{name} consumer.cpp)\n"
        f"target_link_libraries(cluster_mode_{name} PRIVATE cuda_emulator::cuda_emulator)\n"
    )
    subprocess.run(
        [
            "cmake",
            "-S",
            str(src),
            "-B",
            str(bld),
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], check=True, capture_output=True, text=True)
    relocated_bin = run_dir / f"cluster_mode_{name}"
    shutil.move(str(bld / f"cluster_mode_{name}"), str(relocated_bin))
    shutil.rmtree(bld)
    return subprocess.run([str(relocated_bin), str(launches_txt)], capture_output=True, text=True, timeout=120)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: check.py BUILD_DIR LAUNCHES_TXT [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    launches_txt = Path(sys.argv[2]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[3] if len(sys.argv) == 4 else "")
    with tempfile.TemporaryDirectory(prefix="cluster-mode-installed-") as tmp:
        work = Path(tmp)
        orig = work / "package-orig"
        prefix = work / "package-relocated"
        install_cmd = ["cmake", "--install", str(build_dir), "--prefix", str(orig)]
        if build_type:
            install_cmd += ["--config", build_type]
        subprocess.run(install_cmd, check=True, capture_output=True, text=True)
        shutil.move(str(orig), str(prefix))
        if orig.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {orig}")
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)

        # 1. Clean relocated installed package: all 6 retained attribute-17 rows rejected + both ordinary launches succeed afterward.
        clean = build_and_run(prefix, work, "clean", launches_txt, build_type)
        if clean.returncode != 0 or clean.stderr:
            sys.exit(f"FAIL clean installed consumer ({build_type}) returned {clean.returncode}\n{clean.stdout}{clean.stderr}")
        print(f"({build_type}) {clean.stdout.strip()}")

        # 2. Fault control: installed launch_ex.h incorrectly accepts attribute 17.
        fault_prefix = work / "package-fault"
        shutil.copytree(prefix, fault_prefix)
        headers = list(fault_prefix.rglob("launch_ex.h"))
        if len(headers) != 1:
            sys.exit(f"FAIL expected 1 installed launch_ex.h, found {headers}")
        text = headers[0].read_text()
        if text.count(TARGET_LINE) != 1:
            sys.exit("FAIL could not locate cudaLaunchAttributePortableClusterSizeMode stop in installed launch_ex.h")
        headers[0].write_text(text.replace(TARGET_LINE, '      case cudaLaunchAttributePortableClusterSizeMode:\n        break;\n        stop(', 1))

        fault = build_and_run(fault_prefix, work, "fault", launches_txt, build_type)
        wrong_lines = [line for line in fault.stdout.splitlines() if line.startswith("WRONG ")]
        if fault.returncode == 0 or len(wrong_lines) != 6:
            sys.exit(f"FAIL fault control ({build_type}) did not catch all 6 accepted attribute-17 rows (rc={fault.returncode}, caught={len(wrong_lines)})\n{fault.stdout}{fault.stderr}")
        print(f"({build_type}) ok fault control: accepting attribute 17 caught ({len(wrong_lines)} of 6 rows flagged)")


if __name__ == "__main__":
    main()
