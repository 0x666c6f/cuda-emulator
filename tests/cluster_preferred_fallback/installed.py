#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Relocated installed-package verification for cluster_preferred_fallback.

Installs cuda_emulator into a staging prefix, relocates the package, validates it
with tools/check_core.py --package, builds check.cpp from an isolated downstream
CMake consumer with no source-tree links, relocates the built binary and a copy of
the retained tests/cluster/preferred.json evidence, removes consumer source/build
trees, runs all 8 fallback launches + 4 incompatible-grid refusals, and confirms
both --wrong-preference-control and a mutated preferred.json (forms rr -> PP) are
rejected."""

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


def mutate_fallback_forms(src_path: Path, dst_path: Path) -> None:
    text = src_path.read_text(encoding="utf-8")
    key = '"grid 28x1x1, cluster 2x1x1, preferred 14x1x1": {'
    pos = text.find(key)
    if pos == -1:
        sys.exit(f"FAIL: could not locate fallback key in {src_path}")
    end = text.find("}", pos)
    block = text[pos : end + 1]
    if '"forms": "rr"' not in block:
        sys.exit(f"FAIL: unexpected forms in {src_path} for 28x1x1/14x1x1")
    mutated_block = block.replace('"forms": "rr"', '"forms": "PP"', 1)
    dst_path.write_text(text[:pos] + mutated_block + text[end + 1 :], encoding="utf-8")


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: installed.py BUILD_DIR PREFERRED_JSON [BUILD_TYPE]")
    build_dir = Path(sys.argv[1]).resolve()
    preferred_json = Path(sys.argv[2]).resolve()
    build_type = detect_build_type(build_dir, sys.argv[3] if len(sys.argv) == 4 else "")

    with tempfile.TemporaryDirectory(prefix="cluster-preferred-fallback-installed-") as tmp:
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
            "project(cluster_preferred_fallback_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_preferred_fallback_consumer check.cpp)\n"
            "target_link_libraries(cluster_preferred_fallback_consumer PRIVATE cuda_emulator::cuda_emulator)\n",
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

        # 4. Relocate the consumer executable and golden evidence; remove consumer source/build trees.
        relocated_bin = run_dir / "cluster_preferred_fallback_consumer"
        relocated_json = run_dir / "preferred.json"
        mutated_json = run_dir / "preferred_mutated.json"
        shutil.move(str(bld / "cluster_preferred_fallback_consumer"), str(relocated_bin))
        shutil.copy2(preferred_json, relocated_json)
        mutate_fallback_forms(relocated_json, mutated_json)
        shutil.rmtree(bld)
        shutil.rmtree(src)

        # 5. Run the relocated consumer against retained preferred.json.
        done = subprocess.run([str(relocated_bin), str(relocated_json)], capture_output=True, text=True, timeout=90)
        expected = "PASS: 8 fallback launches, 4 incompatible-grid refusals, exact callbacks and untouched guards"
        if done.returncode != 0 or expected not in done.stdout or done.stderr:
            sys.exit(
                f"FAIL relocated preferred-fallback consumer ({build_type}) returned {done.returncode}\n"
                f"stdout: {done.stdout}\nstderr: {done.stderr}"
            )

        # 6. Wrong-preference control: expecting preferred 14x1x1 instead of fallen-back 2x1x1 must fail non-zero.
        wrong = subprocess.run(
            [str(relocated_bin), str(relocated_json), "--wrong-preference-control"],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if wrong.returncode == 0:
            sys.exit(f"FAIL relocated consumer ({build_type}) accepted --wrong-preference-control")

        # 7. Mutated retained golden control (forms rr -> PP) must fail non-zero.
        bad_golden = subprocess.run([str(relocated_bin), str(mutated_json)], capture_output=True, text=True, timeout=90)
        if bad_golden.returncode == 0:
            sys.exit(f"FAIL relocated consumer ({build_type}) accepted mutated preferred.json")

        print(
            f"({build_type}) relocated preferred-fallback consumer PASS: {done.stdout.strip()}; "
            "wrong-preference and mutated-golden controls rejected"
        )


if __name__ == "__main__":
    main()
