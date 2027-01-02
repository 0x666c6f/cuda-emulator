# SPDX-License-Identifier: Apache-2.0
"""Install cuda_emulator to a staging prefix, relocate the installed package,
validate it independently with tools/check_core.py --package, and build/run
the portable 2x2x2 DSMEM fixed-Y partial-peer X/Z replay (check.cpp) from a relocated
isolated downstream CMake consumer with source and build trees removed.
Also verifies a 1-bit boundary mutation in the reference file is rejected."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_STDOUT = (
    "cluster_dsmem_partial_peer_xz_2x2x2: 8 launches (1152 words/schedule, 4 schedules) "
    "exact vs CPU ref and frozen ref; wrong-peer control detected across all 4 schedules (40 diffs each)"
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


def mutate_boundary_word(src_path: Path, dst_path: Path) -> None:
    lines = src_path.read_text().splitlines()
    parts = lines[1].split()
    # parts[0]=case, parts[1]=name, parts[2]=count=576, parts[3..]=words; rank 2 dst[7] is parts[3 + 2*72 + 7] = parts[154]
    orig = int(parts[154], 16)
    parts[154] = f"{orig ^ 1:08x}"
    lines[1] = " ".join(parts)
    dst_path.write_text("\n".join(lines) + "\n")


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: installed.py BUILD_DIR REF_TXT [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    ref_txt = Path(sys.argv[2]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[3] if len(sys.argv) == 4 else "")
    with tempfile.TemporaryDirectory(prefix="cluster-dsmem-partial-peer-xz-2x2x2-installed-") as tmp:
        work = Path(tmp)
        stage_prefix = work / "stage-prefix"
        relocated_prefix = work / "relocated-package"
        src = work / "consumer"
        bld = work / "consumer-build"
        run_dir = work / "relocated-run"
        src.mkdir()
        run_dir.mkdir()

        install_cmd = ["cmake", "--install", str(build_dir), "--prefix", str(stage_prefix)]
        if build_type:
            install_cmd += ["--config", build_type]
        subprocess.run(install_cmd, check=True, capture_output=True, text=True)
        shutil.move(str(stage_prefix), str(relocated_prefix))
        if stage_prefix.exists():
            sys.exit(f"FAIL staging prefix still exists after relocation: {stage_prefix}")

        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(relocated_prefix)],
            check=True,
        )

        shutil.copy2(HERE / "check.cpp", src / "check.cpp")
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_dsmem_partial_peer_xz_2x2x2_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dsmem_partial_peer_xz_2x2x2_consumer check.cpp)\n"
            "target_link_libraries(cluster_dsmem_partial_peer_xz_2x2x2_consumer PRIVATE cuda_emulator::cuda_emulator)\n"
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

        relocated_bin = run_dir / "cluster_dsmem_partial_peer_xz_2x2x2_consumer"
        relocated_ref = run_dir / "ref.txt"
        mutated_ref = run_dir / "ref_mutated.txt"
        shutil.move(str(bld / "cluster_dsmem_partial_peer_xz_2x2x2_consumer"), str(relocated_bin))
        shutil.copy2(ref_txt, relocated_ref)
        mutate_boundary_word(relocated_ref, mutated_ref)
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
            sys.exit(f"FAIL relocated installed consumer ({build_type}) accepted 1-bit boundary mutated reference")

        print(f"relocated installed consumer ({build_type}) PASS: {done.stdout.strip()}; boundary mutation rejected")


if __name__ == "__main__":
    main()
