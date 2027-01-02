# SPDX-License-Identifier: Apache-2.0
"""Run the frozen, independently verified copy-kind probe and its control."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

FIXTURE = Path(__file__).resolve().parents[1] / "installed_runtime_copy_kind_enum"
sys.path.insert(0, str(FIXTURE))

from check import ASSERTION_COUNT, EXPECTED, check_relocation, parse_enum, require


def compile_probe(prefix, directory, mode, old_paths, *, expect_success=True):
    configs = list(prefix.rglob("cuda_emulator-config.cmake"))
    require(len(configs) == 1, "expected one installed package config")
    project = directory.with_name(f"{directory.name} consumer")
    shutil.copytree(FIXTURE / "consumer", project)
    subprocess.run(
        ["cmake", "-G", "Unix Makefiles", "-S", project, "-B", directory,
         f"-DCMAKE_BUILD_TYPE={mode}", f"-Dcuda_emulator_DIR={configs[0].parent}"],
        check=True, stdout=subprocess.DEVNULL,
    )
    result = subprocess.run(
        ["cmake", "--build", directory, "--target", "normal"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    require((result.returncode == 0) == expect_success, result.stdout)
    header, _ = check_relocation(prefix, directory, old_paths, require_object=expect_success)
    return header, result.stdout


def replay(build, mode, work):
    original = work / "original"
    relocated = work / "relocated package"
    subprocess.run(
        ["cmake", "--install", build, "--config", mode, "--prefix", original],
        check=True, stdout=subprocess.DEVNULL,
    )
    original.rename(relocated)
    require(not original.exists(), "original installation prefix is still present")
    old_paths = (FIXTURE.parents[1], build, original)
    header, _ = compile_probe(relocated, work / "nominal", mode, old_paths)
    require(parse_enum(header.read_text(), "relocated emulator") == EXPECTED,
            "relocated copy-kind values differ from the verified CUDA 13.5 values")
    print(f"relocated C++17: {ASSERTION_COUNT}/{ASSERTION_COUNT} assertions passed")

    altered = work / "swapped-kind package"
    shutil.copytree(relocated, altered)
    private_header = altered / header.relative_to(relocated)
    source = private_header.read_text()
    host = "cudaMemcpyHostToDevice = 1"
    device = "cudaMemcpyDeviceToHost = 2"
    require(source.count(host) == 1 and source.count(device) == 1,
            "expected unique swap sites in the installed header")
    changed = source.replace(host, "cudaMemcpyHostToDevice = 2")
    changed = changed.replace(device, "cudaMemcpyDeviceToHost = 1")
    private_header.write_text(changed)

    _, output = compile_probe(altered, work / "control", mode, old_paths + (relocated,),
                              expect_success=False)
    for assertion in ("host to device value", "device to host value"):
        require(f"static assertion failed: {assertion}" in output,
                f"swapped-kind control missed {assertion}\n{output}")
        print(f"swapped-kind control rejected: {assertion}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="copy_kind_enum_") as folder:
        replay(Path(sys.argv[1]).resolve(), sys.argv[2], Path(folder))
