# SPDX-License-Identifier: Apache-2.0
"""Install cuda_emulator to a temporary prefix and build/run cluster_dims across separate TUs against the installed package."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: installed.py BUILD_DIR GB10_TXT")
    build_dir = Path(sys.argv[1]).resolve()
    gb10_txt = Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory(prefix="cluster-dims-installed-") as tmp:
        base = Path(tmp)
        prefix = base / "package"
        src = base / "consumer"
        cbuild = base / "consumer-build"
        src.mkdir()
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(prefix)], check=True)
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)
        for name in ("check.cpp", "tu_kernels.h", "tu_a.cpp", "tu_b.cpp", "tu_c.cpp", "tu_control.cpp"):
            shutil.copy2(HERE / name, src / name)
        (src / "atomics_fence").mkdir()
        shutil.copy2(ROOT / "tests" / "atomics_fence" / "cases.h", src / "atomics_fence" / "cases.h")
        # Rewrite the relative include to match the standalone consumer tree.
        text = (src / "check.cpp").read_text().replace('#include "../atomics_fence/cases.h"', '#include "atomics_fence/cases.h"')
        (src / "check.cpp").write_text(text)
        (src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(cluster_dims_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator 0.2 REQUIRED)\n"
            "add_executable(cluster_dims_consumer check.cpp tu_a.cpp tu_b.cpp tu_c.cpp tu_control.cpp)\n"
            "target_link_libraries(cluster_dims_consumer PRIVATE cuda_emulator::cuda_emulator)\n"
        )
        subprocess.run(["cmake", "-S", str(src), "-B", str(cbuild), f"-DCMAKE_PREFIX_PATH={prefix}"], check=True)
        subprocess.run(["cmake", "--build", str(cbuild), "--parallel", "2"], check=True)
        done = subprocess.run([str(cbuild / "cluster_dims_consumer"), str(gb10_txt)], capture_output=True, text=True, check=True)
        print(done.stdout.strip())


if __name__ == "__main__":
    main()
