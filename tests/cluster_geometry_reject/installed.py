#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_geometry_reject."""

import pathlib
import shutil
import subprocess
import sys
import tempfile


def mutate_grid3_row(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Mutate the retained GB10 incompatible grid=3 cluster=2 rejection row (launch=912,912 -> launch=0,0)."""
    text = src_path.read_text(encoding="utf-8")
    needle = "case portable width=2 mode=-1 threads=32 grid=3 smem=0 potential=912,912,-99 active=912,912,-99 launch=912,912 sync=0"
    if needle not in text:
        sys.exit(f"FAIL: could not locate retained grid=3 rejection row in {src_path}")
    dst_path.write_text(
        text.replace(needle, needle.replace("launch=912,912", "launch=0,0", 1), 1),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <preferred_json> <occupancy_gb10_txt> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    preferred_json = pathlib.Path(sys.argv[2]).resolve()
    occupancy_txt = pathlib.Path(sys.argv[3]).resolve()
    build_type = sys.argv[4] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_geometry_reject_installed_") as tmp:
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
            "project(cluster_geometry_reject_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_geometry_reject_consumer check.cpp)\n"
            "target_link_libraries(cluster_geometry_reject_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_geometry_reject_consumer"
        relocated_pref = run_dir / "preferred.json"
        relocated_occ = run_dir / "gb10.txt"
        mutated_occ = run_dir / "gb10_mutated.txt"
        shutil.move(str(bld / "cluster_geometry_reject_consumer"), str(relocated_bin))
        shutil.copy2(preferred_json, relocated_pref)
        shutil.copy2(occupancy_txt, relocated_occ)
        mutate_grid3_row(relocated_occ, mutated_occ)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run(
            [str(relocated_bin), str(relocated_pref), str(relocated_occ)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if (
            done.returncode != 0
            or "20 cases, 0 not as declared" not in done.stdout
            or "all rejected launches suppressed callbacks" not in done.stdout
            or done.stderr
        ):
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        bad = subprocess.run(
            [str(relocated_bin), str(relocated_pref), str(mutated_occ)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if bad.returncode == 0:
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted mutated grid=3 gb10.txt")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; grid=3 mutation rejected")


if __name__ == "__main__":
    main()
