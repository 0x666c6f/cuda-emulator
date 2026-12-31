#!/usr/bin/env python3
"""Compile-only CUDA 13.5 Runtime copy-kind enum checks."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONSUMER = HERE / "consumer"
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
ASSERTION_COUNT = 16
EXPECTED = {
    "cudaMemcpyHostToHost": 0,
    "cudaMemcpyHostToDevice": 1,
    "cudaMemcpyDeviceToHost": 2,
    "cudaMemcpyDeviceToDevice": 3,
    "cudaMemcpyDefault": 4,
}


class Failure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_enum(text, label):
    """Extract the public enumerator names and values from one declaration."""
    match = re.search(
        r"\benum(?:\s+__device_builtin__)?\s+cudaMemcpyKind\s*\{(.*?)\}\s*;",
        text,
        re.DOTALL,
    )
    require(match is not None, f"cannot find {label} cudaMemcpyKind declaration")
    body = re.sub(r"/\*.*?\*/", "", match.group(1), flags=re.DOTALL)
    body = re.sub(r"//[^\n]*", "", body)
    values = {}
    for entry in body.split(","):
        item = re.search(
            r"\b(cudaMemcpy[A-Za-z0-9_]+)\s*=\s*(-?\d+)\b", entry
        )
        if item:
            require(item.group(1) not in values,
                    f"duplicate {item.group(1)} in {label} declaration")
            values[item.group(1)] = int(item.group(2))
    require(values, f"no enumerators found in {label} declaration")
    return values


def compare_declarations(cuda_text, emulator_text):
    """Return both sides and make overlap differences explicit."""
    cuda = parse_enum(cuda_text, "CUDA 13.5")
    emulator = parse_enum(emulator_text, "emulator")
    names = sorted(set(cuda) | set(emulator))
    different = [name for name in names if cuda.get(name) != emulator.get(name)]
    return {
        "cuda": cuda,
        "emulator": emulator,
        "overlap": sorted(set(cuda) & set(emulator)),
        "missing_from_emulator": sorted(set(cuda) - set(emulator)),
        "extra_in_emulator": sorted(set(emulator) - set(cuda)),
        "different_values": different,
        "values_match": not different,
    }


def check_relocation(prefix, consumer_build, old_paths, require_object=True):
    """Check that the object-only consumer used the moved installed header."""
    headers = list(prefix.rglob("driver_types.h"))
    archives = list(prefix.rglob("libcuda_emulator_sim.a"))
    require(len(headers) == 1 and len(archives) == 1,
            "could not identify the installed driver header and emulator archive")
    for script in prefix.rglob("*.cmake"):
        text = script.read_text()
        for old in old_paths:
            require(str(old) not in text,
                    f"{script.name} retains an original prefix: {old}")

    objects = consumer_build / "CMakeFiles" / "normal.dir"
    dependencies_path = objects / "abi.cpp.o.d"
    flags_path = objects / "flags.make"
    require(flags_path.is_file(), f"missing object flags below {objects}")
    if require_object:
        require(dependencies_path.is_file(),
                f"missing object dependencies below {objects}")
    flags = flags_path.read_text().replace("\\ ", " ")
    require(str(prefix) in flags, "consumer flags do not contain the relocated prefix")
    for old in old_paths:
        require(str(old) not in flags,
                f"consumer flags retain an original library path: {old}")
    if dependencies_path.is_file():
        dependencies = (dependencies_path.read_text()
                        .replace("\\\n", " ").replace("\\ ", " "))
        if require_object:
            require(str(headers[0]) in dependencies,
                    "consumer did not read the relocated driver_types.h")
        for old in old_paths:
            require(str(old) not in dependencies,
                    f"consumer dependencies retain an original library path: {old}")
    require(not (objects / "link.txt").exists(),
            "object-only consumer unexpectedly generated a link step")
    return headers[0], archives[0]


def main(work, mode, cuda_root):
    require(not work.exists(), f"output directory already exists: {work}")
    require(work != ROOT and ROOT not in work.parents,
            "the work directory must be outside the source tree")
    work.mkdir(parents=True)
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()

    # Do not inherit package, compiler, or CMake search settings from the caller.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "LC_ALL": "C",
    }
    record = {
        "status": "running",
        "mode": mode,
        "steps": {},
        "assertions": {"supported": ASSERTION_COUNT},
        "cuda_reference": {},
        "declaration_overlap": {},
        "controls": {},
        "errors": [],
    }

    def save():
        (work / "result.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )

    def run(step, command, *, expected_rc=0):
        argv = [str(part) for part in command]
        done = subprocess.run(
            argv,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=600,
        )
        (work / "logs" / f"{step}.log").write_text(
            f"{shlex.join(argv)}\n{done.stdout}exit {done.returncode}\n"
        )
        record["steps"][step] = {
            "command": argv,
            "returncode": done.returncode,
            "output": done.stdout,
        }
        save()
        if expected_rc is None:
            require(done.returncode != 0,
                    f"{step} unexpectedly succeeded\n{done.stdout}")
        else:
            require(done.returncode == expected_rc,
                    f"{step} returned {done.returncode}, expected {expected_rc}\n{done.stdout}")
        return done

    try:
        abi_source = (CONSUMER / "abi.cpp").read_text()
        require(abi_source.count("static_assert(") == ASSERTION_COUNT,
                "the consumer source does not contain the expected assertions")

        cuda_include = cuda_root / "include"
        cuda_driver = cuda_include / "driver_types.h"
        cuda_runtime = cuda_include / "cuda_runtime_api.h"
        cuda_cuda = cuda_include / "cuda.h"
        require(cuda_driver.is_file() and cuda_runtime.is_file() and cuda_cuda.is_file(),
                f"missing CUDA 13.5 headers below {cuda_include}")
        require("#define CUDA_VERSION 13050" in cuda_cuda.read_text(),
                f"not CUDA 13.5 headers: {cuda_root}")
        require(re.search(r"#define\s+CUDART_VERSION\s+13050\b",
                          cuda_runtime.read_text()) is not None,
                f"not CUDA Runtime 13.5 headers: {cuda_root}")
        cuda_text = cuda_driver.read_text()

        # Compile the identical source against the local CUDA reference first.
        cuda_object = work / "cuda-reference.o"
        run("cuda-reference-build",
            ("c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
             f"-I{cuda_include}", "-c", CONSUMER / "abi.cpp", "-o", cuda_object))
        require(cuda_object.is_file() and cuda_object.stat().st_size > 0,
                "CUDA reference did not produce an object")
        record["cuda_reference"] = {
            "root": str(cuda_root),
            "include": str(cuda_include),
            "driver_types_sha256": sha256(cuda_driver),
            "object": str(cuda_object),
            "object_sha256": sha256(cuda_object),
            "assertions": ASSERTION_COUNT,
        }
        save()
        print(f"CUDA 13.5 reference: {ASSERTION_COUNT} assertions passed")

        # Build only from a copy of the library's own source files.
        source = work / "library source"
        build = work / "library build"
        prefix = work / "first install"
        source.mkdir()
        for name in LIBRARY:
            origin = ROOT / name
            require(origin.exists(), f"missing library input: {origin}")
            destination = source / name
            if origin.is_dir():
                shutil.copytree(origin, destination)
            else:
                shutil.copy2(origin, destination)
        run("library-configure",
            ("cmake", "-G", "Unix Makefiles", "-S", source, "-B", build,
             "-DBUILD_TESTING=OFF", f"-DCMAKE_BUILD_TYPE={mode}",
             f"-DCMAKE_INSTALL_PREFIX={prefix}"))
        run("library-build", ("cmake", "--build", build, "--parallel", "2"))
        run("library-install", ("cmake", "--install", build))

        # Move the prefix and remove every original build/search path.
        moved = work / "moved install" / "with spaces"
        moved.parent.mkdir()
        prefix.rename(moved)
        shutil.rmtree(source)
        shutil.rmtree(build)
        require(not prefix.exists() and not source.exists() and not build.exists(),
                "an original library path still exists")
        old_paths = (ROOT, source, build, prefix)
        record["relocated_prefix"] = str(moved)
        save()
        print("positive: install moved; original source, build and prefix are absent")

        def consumer(name, install, extra_old_paths=(), expected_rc=0):
            project = work / f"{name} consumer"
            consumer_build = work / f"{name} build"
            shutil.copytree(CONSUMER, project)
            run(f"{name}-configure",
                ("cmake", "-G", "Unix Makefiles", "-S", project, "-B", consumer_build,
                 f"-DCMAKE_BUILD_TYPE={mode}", f"-DCMAKE_PREFIX_PATH={install}"))
            done = run(f"{name}-build",
                       ("cmake", "--build", consumer_build, "--parallel", "2"),
                       expected_rc=expected_rc)
            configs = list(install.rglob("cuda_emulator-config.cmake"))
            require(len(configs) == 1,
                    f"{name}: expected one installed package config")
            cache = (consumer_build / "CMakeCache.txt").read_text().splitlines()
            found = [line.split("=", 1)[1] for line in cache
                     if line.startswith("cuda_emulator_DIR:")]
            require(len(found) == 1 and
                    Path(found[0]).resolve() == configs[0].parent.resolve(),
                    f"{name}: package did not come from the relocated prefix")
            header, archive = check_relocation(
                install, consumer_build, old_paths + tuple(extra_old_paths),
                require_object=(expected_rc == 0),
            )
            if expected_rc == 0:
                require((consumer_build / "CMakeFiles" / "normal.dir" /
                         "abi.cpp.o").is_file(),
                        f"{name}: object library did not produce abi.cpp.o")
            return done, header, archive

        _, header, archive = consumer("normal", moved)
        emulator_text = header.read_text()
        overlap = compare_declarations(cuda_text, emulator_text)
        require(overlap["cuda"] == EXPECTED,
                f"unexpected CUDA enum values: {overlap['cuda']}")
        require(overlap["emulator"] == EXPECTED,
                f"unexpected emulator enum values: {overlap['emulator']}")
        require(overlap["values_match"] and not overlap["different_values"],
                f"enum declarations differ: {overlap['different_values']}")
        record["declaration_overlap"] = overlap
        record["nominal"] = {
            "header": str(header),
            "header_sha256": sha256(header),
            "archive": str(archive),
            "assertions": ASSERTION_COUNT,
            "link_step": False,
        }
        save()
        print(f"relocated normal consumer: {ASSERTION_COUNT}/{ASSERTION_COUNT} assertions passed")
        print("declaration overlap: all five names and values match")
        print(f"installed header: {header}")
        print("object-only consumer: no link step")

        # Swap two values only in a private copy of the installed header. Both
        # alterations must be visible to the textual overlap audit and compiler.
        mutated = work / "swapped-kind install"
        shutil.copytree(moved, mutated)
        mutated_header = mutated / "include" / "cuda-emulator" / "include" / "driver_types.h"
        original = mutated_header.read_text()
        old_host = "cudaMemcpyHostToDevice = 1"
        old_device = "cudaMemcpyDeviceToHost = 2"
        require(original.count(old_host) == 1 and original.count(old_device) == 1,
                "swapped-kind mutation sites are not unique")
        changed = original.replace(old_host, "cudaMemcpyHostToDevice = 2", 1)
        changed = changed.replace(old_device, "cudaMemcpyDeviceToHost = 1", 1)
        require(changed != original, "failed to inject swapped-kind control")
        mutated_header.write_text(changed)
        changed_overlap = compare_declarations(cuda_text, changed)
        expected_different = ["cudaMemcpyDeviceToHost", "cudaMemcpyHostToDevice"]
        require(not changed_overlap["values_match"] and
                changed_overlap["different_values"] == expected_different,
                f"swapped-kind control was not visible to overlap audit: {changed_overlap}")
        done, _, _ = consumer("swapped-kind", mutated, (moved,), expected_rc=None)
        output = done.stdout
        required_assertions = ("host to device value", "device to host value")
        require("static assertion failed" in output and
                all(message in output for message in required_assertions),
                f"swapped-kind control failed for an unexpected reason\n{output}")
        record["controls"]["swapped_kind"] = {
            "returncode": done.returncode,
            "required_assertions": list(required_assertions),
            "detected": True,
            "mutation": "cudaMemcpyHostToDevice: 1 -> 2; cudaMemcpyDeviceToHost: 2 -> 1",
            "overlap_different_values": changed_overlap["different_values"],
        }
        save()
        print("swapped-kind control caught: overlap audit and both swapped-value assertions")

        record["status"] = "passed"
        record["enum_result"] = "passed"
        record["swapped_kind_control"] = "caught"
        save()
        print(f"installed_runtime_copy_kind_enum: PASS ({mode})")
        return 0
    except Failure as error:
        record["status"] = "failed"
        record["errors"].append(str(error))
        save()
        print(f"installed_runtime_copy_kind_enum: FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        record["status"] = "error"
        record["errors"].append(f"{type(error).__name__}: {error}")
        record["traceback"] = traceback.format_exc()
        save()
        print(f"installed_runtime_copy_kind_enum: ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit(
            "usage: python3 check.py NEW_DIRECTORY [Debug|Release] [CUDA_13_5_ROOT]"
        )
    selected_mode = sys.argv[2] if len(sys.argv) >= 3 else "Release"
    if selected_mode not in ("Debug", "Release"):
        raise SystemExit("mode must be Debug or Release")
    selected_root = (Path(sys.argv[3]).resolve() if len(sys.argv) == 4
                     else Path("/usr/local/cuda-13.5"))
    raise SystemExit(main(Path(sys.argv[1]).resolve(), selected_mode, selected_root))
