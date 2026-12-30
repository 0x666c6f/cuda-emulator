#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_multicast_mask_installed."""

import pathlib
import shutil
import subprocess
import sys
import tempfile


def mutate_multicast_digest(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Mutate 1 hex digit of the retained 5-block non-contiguous multicast GB10 SHA-256 digest."""
    text = src_path.read_text(encoding="utf-8")
    needle = "19cfeb94f0aee5edfbd894549c1eae4322818404a4ba24e4dc43c2cca99e00c1"
    if needle not in text:
        sys.exit(f"FAIL: could not locate retained 5-block multicast digest in {src_path}")
    dst_path.write_text(
        text.replace(needle, "19cfeb94f0aee5edfbd894549c1eae4322818404a4ba24e4dc43c2cca99e00c2", 1),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <gb10_json> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    gb10_json = pathlib.Path(sys.argv[2]).resolve()
    build_type = sys.argv[3] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_multicast_mask_installed_") as tmp:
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
            "project(cluster_multicast_mask_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_multicast_mask_consumer check.cpp)\n"
            "target_link_libraries(cluster_multicast_mask_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_multicast_mask_consumer"
        relocated_json = run_dir / "gb10.json"
        mutated_json = run_dir / "gb10_mutated.json"
        shutil.move(str(bld / "cluster_multicast_mask_consumer"), str(relocated_bin))
        shutil.copy2(gb10_json, relocated_json)
        mutate_multicast_digest(relocated_json, mutated_json)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run([str(relocated_bin), str(relocated_json)], capture_output=True, text=True, timeout=90)
        if (
            done.returncode != 0
            or "PASS cluster_multicast_mask_installed: 3x1x1 & 5x1x1 (544 words) x 4 schedules match GB10 SHA-256" not in done.stdout
            or "widened-mask controls caught (3x1x1=48, 5x1x1=80)" not in done.stdout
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
