#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_launch_attribute_order.

Installs cuda_emulator into a staging prefix, relocates the package, validates it
with tools/check_core.py --package, builds check.cpp from an isolated downstream
CMake consumer with no source-tree links, relocates the built binary, removes the
consumer source and build trees, runs all 18 reversed-order extended launches and
8 refusal controls, and confirms the deliberately wrong incompatible-dimension
control is rejected."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def detect_build_type(build_dir: Path, explicit: str) -> str:
    if explicit:
        return explicit
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.startswith("CMAKE_BUILD_TYPE:"):
                val = line.split("=", 1)[1].strip()
                if val:
                    return val
    return "Release"


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: installed.py BUILD_DIR [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[2] if len(sys.argv) == 3 else "")

    with tempfile.TemporaryDirectory(prefix="cluster-launch-attr-order-installed-") as tmp:
        work = Path(tmp)
        stage_prefix = work / "stage-prefix"
        relocated_prefix = work / "relocated-package"
        src = work / "consumer-src"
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
            "project(cluster_launch_attribute_order_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_launch_attribute_order_consumer check.cpp)\n"
            "target_link_libraries(cluster_launch_attribute_order_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
            encoding="utf-8",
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

        # 4. Relocate the consumer executable and remove consumer source/build trees before running.
        relocated_bin = run_dir / "cluster_launch_attribute_order_consumer"
        shutil.move(str(bld / "cluster_launch_attribute_order_consumer"), str(relocated_bin))
        shutil.rmtree(bld)
        shutil.rmtree(src)

        # 5. Run the relocated consumer and verify exact summary + empty stderr.
        done = subprocess.run([str(relocated_bin)], capture_output=True, text=True, timeout=90)
        expected = "PASS: 18 valid reversed-order launches, 8 refusal controls, exact callbacks and untouched guards"
        if done.returncode != 0 or expected not in done.stdout or done.stderr:
            sys.exit(
                f"FAIL relocated consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        # 6. Deliberately wrong control: incompatible dimension expected to succeed must fail non-zero.
        wrong = subprocess.run([str(relocated_bin), "--wrong-control"], capture_output=True, text=True, timeout=90)
        if wrong.returncode == 0:
            sys.exit(f"FAIL relocated consumer ({build_type}) accepted --wrong-control incompatible launch")

        print(f"({build_type}) relocated launch-attribute-order consumer PASS: {done.stdout.strip()}; wrong control rejected")


if __name__ == "__main__":
    main()
