#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_query_rank_installed."""

import pathlib
import shutil
import subprocess
import sys
import tempfile


def mutate_gb10_digest(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Mutate 1 hex digit of the retained single-block 1x1x1 GB10 SHA-256 digest."""
    text = src_path.read_text(encoding="utf-8")
    needle = "d7687115c4d34b73d21b6cd4e8a5474ce412d6fb479a74aa8b69356d1947b737"
    if needle not in text:
        sys.exit(f"FAIL: could not locate retained 1x1x1 digest in {src_path}")
    dst_path.write_text(
        text.replace(needle, "d7687115c4d34b73d21b6cd4e8a5474ce412d6fb479a74aa8b69356d1947b738", 1),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <gb10_json> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    gb10_json = pathlib.Path(sys.argv[2]).resolve()
    build_type = sys.argv[3] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_query_rank_installed_") as tmp:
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

        shutil.copy2(fixture_dir / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_query_rank_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_query_rank_consumer check.cpp)\n"
            "target_link_libraries(cluster_query_rank_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_query_rank_consumer"
        relocated_json = run_dir / "gb10.json"
        mutated_json = run_dir / "gb10_mutated.json"
        shutil.move(str(bld / "cluster_query_rank_consumer"), str(relocated_bin))
        shutil.copy2(gb10_json, relocated_json)
        mutate_gb10_digest(relocated_json, mutated_json)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run([str(relocated_bin), str(relocated_json)], capture_output=True, text=True, timeout=90)
        if (
            done.returncode != 0
            or "PASS cluster_query_rank_installed: 4 cases (5632 words) x 4 schedules match GB10 SHA-256" not in done.stdout
            or "swapped-axis controls caught" not in done.stdout
            or done.stderr
        ):
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        bad = subprocess.run([str(relocated_bin), str(mutated_json)], capture_output=True, text=True, timeout=90)
        if bad.returncode == 0:
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted mutated gb10.json digest")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; digest mutation rejected")


if __name__ == "__main__":
    main()
