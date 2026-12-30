#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_peer_mapping."""

import pathlib
import shutil
import subprocess
import sys
import tempfile


def mutate_extra_gb10(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Flip 1 bit in the first retained GB10 peer-mapping hash (0:bae7d4a6 -> 0:bae7d4a7)."""
    text = src_path.read_text(encoding="utf-8")
    needle = "0:bae7d4a6"
    if needle not in text:
        sys.exit(f"FAIL: could not locate {needle} in {src_path}")
    dst_path.write_text(text.replace(needle, "0:bae7d4a7", 1), encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <gb10_json> <extra_gb10_txt> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    gb10_json = pathlib.Path(sys.argv[2]).resolve()
    extra_gb10 = pathlib.Path(sys.argv[3]).resolve()
    build_type = sys.argv[4] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_peer_mapping_installed_") as tmp:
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
            "project(cluster_peer_mapping_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_peer_mapping_consumer check.cpp)\n"
            "target_link_libraries(cluster_peer_mapping_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_peer_mapping_consumer"
        relocated_json = run_dir / "gb10.json"
        relocated_extra = run_dir / "extra_gb10.txt"
        mutated_extra = run_dir / "extra_gb10_mutated.txt"
        shutil.move(str(bld / "cluster_peer_mapping_consumer"), str(relocated_bin))
        shutil.copy2(gb10_json, relocated_json)
        shutil.copy2(extra_gb10, relocated_extra)
        mutate_extra_gb10(relocated_extra, mutated_extra)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run(
            [str(relocated_bin), str(relocated_json), str(relocated_extra)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if (
            done.returncode != 0
            or "cluster_peer_mapping PASS: 8 portable 1D/2D/3D layouts" not in done.stdout
            or "swapped-axis controls detected" not in done.stdout
            or done.stderr
        ):
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        bad = subprocess.run(
            [str(relocated_bin), str(relocated_json), str(mutated_extra)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if bad.returncode == 0:
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted 1-bit mutated extra_gb10.txt")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; hash mutation rejected")


if __name__ == "__main__":
    main()
