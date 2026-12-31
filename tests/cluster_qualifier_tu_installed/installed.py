#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package multi-TU verification for cluster_qualifier_tu_installed."""

import pathlib
import shutil
import subprocess
import sys
import tempfile


def mutate_fixed_gb10(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Mutate cluster_size=2 -> cluster_size=3 in the retained no-attribute qualifier GB10 row."""
    text = src_path.read_text(encoding="utf-8")
    needle = "case ctrl_fixed2_grid4_noattr         blocks= 4 launch=0 last=0 sync=0 callbacks=4 cluster_size=2"
    if needle not in text:
        sys.exit(f"FAIL: could not locate retained no-attribute row in {src_path}")
    dst_path.write_text(
        text.replace(needle, needle[:-1] + "3", 1),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <fixed_gb10_txt> <cluster_gb10_json> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    fixed_gb10 = pathlib.Path(sys.argv[2]).resolve()
    cluster_json = pathlib.Path(sys.argv[3]).resolve()
    build_type = sys.argv[4] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_qualifier_tu_installed_") as tmp:
        root = pathlib.Path(tmp)
        install_prefix = root / "install_a"
        relocated_prefix = root / "relocated_b"
        src = root / "consumer_src"
        bld = root / "consumer_bld"
        run_dir = root / "run_isolated"
        src.mkdir()
        run_dir.mkdir()

        subprocess.run(
            ["cmake", "--install", str(build_dir), "--prefix", str(install_prefix)],
            check=True,
            capture_output=True,
            text=True,
        )
        shutil.move(str(install_prefix), str(relocated_prefix))

        for name in ("check.cpp", "tu_kernels.h", "tu_1d.cpp", "tu_2d.cpp", "tu_3d.cpp", "tu_plain.cpp"):
            shutil.copy2(fixture_dir / name, src / name)
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_qualifier_tu_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_qualifier_tu_consumer check.cpp tu_1d.cpp tu_2d.cpp tu_3d.cpp tu_plain.cpp)\n"
            "target_link_libraries(cluster_qualifier_tu_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_qualifier_tu_consumer"
        relocated_fixed = run_dir / "fixed_gb10.txt"
        mutated_fixed = run_dir / "fixed_gb10_mutated.txt"
        relocated_json = run_dir / "gb10.json"
        shutil.move(str(bld / "cluster_qualifier_tu_consumer"), str(relocated_bin))
        shutil.copy2(fixed_gb10, relocated_fixed)
        shutil.copy2(cluster_json, relocated_json)
        mutate_fixed_gb10(relocated_fixed, mutated_fixed)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run(
            [str(relocated_bin), str(relocated_fixed), str(relocated_json)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if (
            done.returncode != 0
            or "PASS cluster_qualifier_tu_installed: 4 TUs (4x1x1, 2x3x1, 2x2x2, plain) x 4 schedules match declared metadata" not in done.stdout
            or "controls caught" not in done.stdout
            or done.stderr
        ):
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        bad = subprocess.run(
            [str(relocated_bin), str(mutated_fixed), str(relocated_json)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if bad.returncode == 0:
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted mutated fixed_gb10.txt")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; metadata mutation rejected")


if __name__ == "__main__":
    main()
