# SPDX-License-Identifier: Apache-2.0
"""Install cuda_emulator to a staging prefix, relocate the installed package,
validate it independently with tools/check_core.py --package, and build/run
the portable 2x2x1 multicast GB10 job 662 replay (check.cpp) from a relocated
isolated downstream CMake consumer with source and build trees removed."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_STDOUT = (
    "OK: 16 launches (3520 words) match frozen 2x2x1 multicast reference; "
    "wrong-mask control caught 8 untouched-peer guard words (32 bytes)"
)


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


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: installed.py BUILD_DIR GB10_TXT [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    gb10_txt = Path(sys.argv[2]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[3] if len(sys.argv) == 4 else "")
    with tempfile.TemporaryDirectory(prefix="cluster-multicast-2x2x1-installed-") as tmp:
        work = Path(tmp)
        stage_prefix = work / "stage-prefix"
        relocated_prefix = work / "relocated-package"
        src = work / "consumer"
        bld = work / "consumer-build"
        run_dir = work / "relocated-run"
        src.mkdir()
        run_dir.mkdir()

        # 1. Install and relocate the package prefix so no staging paths remain.
        install_cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage_prefix)]
        if build_type:
            install_cmd += ["--config", build_type]
        subprocess.run(install_cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage_prefix), str(relocated_prefix))
        if stage_prefix.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage_prefix}")

        # 2. Independent package validation on the relocated install.
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(relocated_prefix)],
            check=True,
        )

        # 3. Build an isolated downstream consumer against the relocated package.
        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_multicast_2x2x1_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_multicast_2x2x1_consumer check.cpp)\n"
            "target_link_libraries(cluster_multicast_2x2x1_consumer PRIVATE cuda_emulator::cuda_emulator)\n"
        )
        subprocess.run(
            [
                "cmake",
                "-S",
                str(src),
                "-B",
                str(bld),
                f"-DCMAKE_BUILD_TYPE={build_type}",
                f"-DCMAKE_PREFIX_PATH={relocated_prefix}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["cmake", "--build", str(bld), "--parallel", "2"],
            check=True,
            capture_output=True,
            text=True,
        )

        # 4. Relocate consumer binary and capture data; delete source and build trees before running.
        relocated_bin = run_dir / "cluster_multicast_2x2x1_consumer"
        relocated_gb10 = run_dir / "gb10.txt"
        shutil.move(str(bld / "cluster_multicast_2x2x1_consumer"), str(relocated_bin))
        shutil.copy2(gb10_txt, relocated_gb10)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run([str(relocated_bin), str(relocated_gb10)], capture_output=True, text=True, timeout=90)
        if done.returncode != 0 or done.stdout.strip() != EXPECTED_STDOUT or done.stderr:
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )
        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}")


if __name__ == "__main__":
    main()
