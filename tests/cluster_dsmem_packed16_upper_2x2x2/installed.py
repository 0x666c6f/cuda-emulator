#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_dsmem_packed16_upper_2x2x2."""

import pathlib
import shutil
import subprocess
import sys
import tempfile

EXPECTED_STDOUT = (
    "PASS cluster_dsmem_packed16_upper_2x2x2: 1152/1152 words x 4 schedules; "
    "whole-word(8) & wrong-peer(16) controls caught"
)


def mutate_upper_halfword(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """Flip 1 bit in smem16[1] (upper halfword of smem[0] == dst[8]) of rank 0."""
    lines = src_path.read_text(encoding="utf-8").splitlines()
    out = []
    mutated = False
    in_store = False
    word_idx = 0
    for line in lines:
        if line.startswith("CASE "):
            in_store = line.startswith("CASE packed16_upper_half_store_2x2x2 ")
            word_idx = 0
            out.append(line)
            continue
        if in_store and not mutated:
            toks = line.split()
            for i, tok in enumerate(toks):
                if word_idx == 8:  # rank 0, dst[8] == smem[0] == {smem16[1], smem16[0]}
                    val = int(tok, 16) ^ 0x00010000
                    toks[i] = f"{val:08x}"
                    mutated = True
                    break
                word_idx += 1
            out.append(" ".join(toks))
        else:
            out.append(line)
    if not mutated:
        sys.exit("FAIL: could not locate rank 0 upper-halfword word in reference")
    dst_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(f"Usage: {sys.argv[0]} <build_dir> <ref_txt> <build_type>")

    build_dir = pathlib.Path(sys.argv[1]).resolve()
    ref_txt = pathlib.Path(sys.argv[2]).resolve()
    build_type = sys.argv[3] or "Release"
    fixture_dir = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory(prefix="cluster_dsmem_packed16_upper_2x2x2_") as tmp:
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
            "project(cluster_dsmem_packed16_upper_2x2x2_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dsmem_packed16_upper_2x2x2_consumer check.cpp)\n"
            "target_link_libraries(cluster_dsmem_packed16_upper_2x2x2_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        relocated_bin = run_dir / "cluster_dsmem_packed16_upper_2x2x2_consumer"
        relocated_ref = run_dir / "ref.txt"
        mutated_ref = run_dir / "ref_mutated.txt"
        shutil.move(str(bld / "cluster_dsmem_packed16_upper_2x2x2_consumer"), str(relocated_bin))
        shutil.copy2(ref_txt, relocated_ref)
        mutate_upper_halfword(relocated_ref, mutated_ref)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        done = subprocess.run([str(relocated_bin), str(relocated_ref)], capture_output=True, text=True, timeout=90)
        if done.returncode != 0 or done.stdout.strip() != EXPECTED_STDOUT or done.stderr:
            sys.exit(
                f"FAIL relocated installed consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        bad = subprocess.run([str(relocated_bin), str(mutated_ref)], capture_output=True, text=True, timeout=90)
        if bad.returncode == 0:
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted 1-bit mutated reference")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; upper-halfword mutation rejected")


if __name__ == "__main__":
    main()
