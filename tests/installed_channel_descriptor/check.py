#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check CUDA 13.5 channel descriptors through a relocated installed package."""

import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONSUMER = HERE / "consumer"
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
REFERENCE = CONSUMER / "cuda135.txt"
REFERENCE_SHA256 = "0e366f3a20df2d4cdb2fb7de7f0f9b72fd09695797e1623fdf8c99a0fd2cb766"


def make_contract():
    """The expected (name, x, y, z, w, kind) rows, in consumer order."""
    rows = []
    groups = (
        ("signed_char", 8, 0),
        ("unsigned_char", 8, 1),
        ("signed_short", 16, 0),
        ("unsigned_short", 16, 1),
        ("signed_int", 32, 0),
        ("unsigned_int", 32, 1),
        ("float", 32, 2),
    )
    for name, bits, kind in groups:
        for suffix, count in (("", 1), ("1", 1), ("2", 2), ("4", 4)):
            values = [bits] * count + [0] * (4 - count) + [kind]
            rows.append((name + suffix, values))
    for name, count in (("half", 1), ("half1", 1), ("half2", 2), ("half4", 4)):
        rows.append((name, [16] * count + [0] * (4 - count) + [2]))
    rows.append(("double", [0, 0, 0, 0, 3]))
    for name, kind in (
        ("mixed_signed", 0),
        ("mixed_unsigned", 1),
        ("mixed_float", 2),
        ("mixed_none", 3),
    ):
        rows.append((name, [8, 16, 32, 64, kind]))
    rows.append(("mixed_zeros", [0, 16, 0, 64, 1]))
    rows.append(("mixed_negative", [-8, 0, 16, -32, 0]))
    return rows


CONTRACT = make_contract()
ROW_COUNT = len(CONTRACT)
SUFFIXES = ("", "1", "2", "4")
WIDTH_NAMES = {
    f"unsigned_{kind}{suffix}"
    for kind in ("char", "short")
    for suffix in SUFFIXES
}
KIND_NAMES = {
    f"{kind}_char{suffix}"
    for kind in ("signed", "unsigned")
    for suffix in SUFFIXES
}


def require(condition, message):
    if not condition:
        raise SystemExit(f"installed_channel_descriptor: FAIL: {message}")


def run(step, command, *, env, work, expected_rc=0):
    done = subprocess.run(
        [str(part) for part in command], cwd=work, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600,
    )
    log = work / "logs" / f"{step}.log"
    log.write_text(
        shlex.join(str(part) for part in command) + "\n" +
        done.stdout + done.stderr + f"exit {done.returncode}\n"
    )
    require(
        done.returncode == expected_rc,
        f"{step} returned {done.returncode}, expected {expected_rc}\n"
        f"{done.stdout}{done.stderr}",
    )
    return done


def parse_rows(data, label):
    lines = data.splitlines()
    require(len(lines) == ROW_COUNT, f"{label} emitted {len(lines)} rows, expected {ROW_COUNT}")
    rows = []
    for index, line in enumerate(lines):
        fields = line.split()
        require(len(fields) == 6, f"{label} row {index} does not have six fields")
        require(fields[0] == CONTRACT[index][0],
                f"{label} row {index} is {fields[0]}, expected {CONTRACT[index][0]}")
        for field in fields[1:]:
            try:
                int(field)
            except ValueError as error:
                raise SystemExit(f"{label} row {index} has a non-numeric field") from error
        rows.append(fields)
    return lines, rows


def check_contract(data):
    _, rows = parse_rows(data, "CUDA reference")
    for row, (name, values) in zip(rows, CONTRACT):
        require(row[1:] == [str(value) for value in values],
                f"CUDA reference {name} does not match the component contract")


def differences(expected, actual):
    """Return all differing descriptor fields after checking names and row count."""
    _, left = parse_rows(expected, "expected")
    _, right = parse_rows(actual, "actual")
    result = []
    for row_number, (want, got) in enumerate(zip(left, right)):
        require(want[0] == got[0], f"row {row_number} changed name")
        for field in range(1, 6):
            if want[field] != got[field]:
                result.append((want[0], field, want[field], got[field]))
    return result


def expected_changes(names, fields):
    result = set()
    for name, values in CONTRACT:
        if name not in names:
            continue
        for field in fields:
            if field == 5 or values[field - 1] != 0:
                result.add((name, field))
    return result


def check_relocation(prefix, consumer_build, old_paths):
    headers = list(prefix.rglob("channel_descriptor.h"))
    archives = list(prefix.rglob("libcuda_emulator_sim.a"))
    require(len(headers) == 1 and len(archives) == 1,
            "could not identify the installed channel header and emulator archive")
    for script in prefix.rglob("*.cmake"):
        text = script.read_text()
        for old in old_paths:
            require(str(old) not in text, f"{script.name} retains {old}")

    objects = consumer_build / "CMakeFiles" / "normal.dir"
    dependencies = (objects / "replay.cpp.o.d").read_text().replace("\\\n", " ").replace("\\ ", " ")
    link = (objects / "link.txt").read_text().replace("\\ ", " ")
    require(str(headers[0]) in dependencies,
            "consumer did not read the relocated channel_descriptor.h")
    require(str(archives[0]) in link, "consumer did not link the relocated emulator archive")
    for old in old_paths:
        require(str(old) not in dependencies and str(old) not in link,
                f"consumer retains an original library path: {old}")
    return headers[0], archives[0]


def check_cuda_reference(work, env, cuda_root, reference_bytes):
    """Compile and run the identical consumer with the local CUDA toolkit."""
    include = cuda_root / "include"
    library = cuda_root / "lib64"
    require((include / "channel_descriptor.h").is_file(), f"missing CUDA header below {include}")
    require((library / "libcudart.so").exists(), f"missing CUDA runtime below {library}")
    binary = work / "cuda-reference"
    run("cuda-reference-build",
        ("c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
         f"-I{include}", CONSUMER / "replay.cpp", f"-L{library}",
         f"-Wl,-rpath,{library}", "-lcudart", "-o", binary),
        env=env, work=work)
    done = run("cuda-reference-run", (binary,), env=env, work=work)
    require(done.stderr == "", f"CUDA reference wrote stderr: {done.stderr}")
    require(done.stdout.encode() == reference_bytes,
            "local CUDA 13.5 output differs from the retained reference")
    print(f"CUDA 13.5 reference regenerated from {cuda_root}; {ROW_COUNT}/{ROW_COUNT} rows match")


def replace_once(text, old, new):
    require(text.count(old) == 1, f"mutation site is not unique: {old}")
    return text.replace(old, new, 1)


def mutate_header(prefix, control):
    header = prefix / "include" / "cuda-emulator" / "include" / "channel_descriptor.h"
    original = header.read_text()
    if control == "width_swap":
        # Keep the types in place and exchange only their width arguments.
        changed = replace_once(
            original,
            "CUDA_EMU_CHANNELS(unsigned char, uchar, 8, Unsigned)",
            "CUDA_EMU_CHANNELS(unsigned char, uchar, 16, Unsigned)",
        )
        changed = replace_once(
            changed,
            "CUDA_EMU_CHANNELS(unsigned short, ushort, 16, Unsigned)",
            "CUDA_EMU_CHANNELS(unsigned short, ushort, 8, Unsigned)",
        )
    elif control == "kind_swap":
        # Keep the types and widths in place and exchange only their kinds.
        changed = replace_once(
            original,
            "CUDA_EMU_CHANNELS(signed char, char, 8, Signed)",
            "CUDA_EMU_CHANNELS(signed char, char, 8, Unsigned)",
        )
        changed = replace_once(
            changed,
            "CUDA_EMU_CHANNELS(unsigned char, uchar, 8, Unsigned)",
            "CUDA_EMU_CHANNELS(unsigned char, uchar, 8, Signed)",
        )
    else:
        raise ValueError(control)
    require(changed != original, f"failed to inject {control}")
    header.write_text(changed)


def main(work, mode, cuda_root=None):
    require(not work.exists(), f"output directory already exists: {work}")
    work.mkdir(parents=True)
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    # Do not inherit compiler include paths, CMake package paths, or a user home.
    env = {"PATH": os.environ["PATH"], "HOME": str(work / "home"),
           "TMPDIR": str(work / "tmp"), "LC_ALL": "C"}

    reference_bytes = REFERENCE.read_bytes()
    require(hashlib.sha256(reference_bytes).hexdigest() == REFERENCE_SHA256,
            "retained CUDA 13.5 reference changed")
    reference_text = reference_bytes.decode()
    check_contract(reference_text)
    if cuda_root is not None:
        check_cuda_reference(work, env, cuda_root, reference_bytes)
    else:
        print("CUDA 13.5 reference: retained frozen transcript (not regenerated)")

    # Build only from a copy of the library's own source files.
    source = work / "library source"
    build = work / "library build"
    prefix = work / "first install"
    source.mkdir()
    for name in LIBRARY:
        origin = ROOT / name
        destination = source / name
        if origin.is_dir():
            shutil.copytree(origin, destination)
        else:
            shutil.copy2(origin, destination)
    run("library-configure",
        ("cmake", "-G", "Unix Makefiles", "-S", source, "-B", build,
         "-DBUILD_TESTING=OFF", f"-DCMAKE_BUILD_TYPE={mode}",
         f"-DCMAKE_INSTALL_PREFIX={prefix}"), env=env, work=work)
    run("library-build", ("cmake", "--build", build, "--parallel", "2"), env=env, work=work)
    run("library-install", ("cmake", "--install", build), env=env, work=work)

    # Relocate and remove everything from which the package was built.
    moved = work / "moved install" / "with spaces"
    moved.parent.mkdir()
    prefix.rename(moved)
    shutil.rmtree(source)
    shutil.rmtree(build)
    require(not prefix.exists() and not source.exists() and not build.exists(),
            "an original library path still exists")
    old_paths = (ROOT, source, build, prefix)

    def consumer(name, install, extra_old_paths=()):
        project = work / f"{name} consumer"
        consumer_build = work / f"{name} build"
        shutil.copytree(CONSUMER, project)
        run(f"{name}-configure",
            ("cmake", "-G", "Unix Makefiles", "-S", project, "-B", consumer_build,
             f"-DCMAKE_BUILD_TYPE={mode}", f"-DCMAKE_PREFIX_PATH={install}"),
            env=env, work=work)
        run(f"{name}-build", ("cmake", "--build", consumer_build, "--parallel", "2"),
            env=env, work=work)
        configs = list(install.rglob("cuda_emulator-config.cmake"))
        require(len(configs) == 1, f"{name}: expected one installed package config")
        cache = (consumer_build / "CMakeCache.txt").read_text().splitlines()
        found = [line.split("=", 1)[1] for line in cache if line.startswith("cuda_emulator_DIR:")]
        require(len(found) == 1 and Path(found[0]).resolve() == configs[0].parent.resolve(),
                f"{name}: package did not come from the relocated prefix")
        check_relocation(install, consumer_build, old_paths + tuple(extra_old_paths))
        done = run(f"{name}-run", (consumer_build / "normal",), env=env, work=work)
        require(done.stderr == "", f"{name}: consumer wrote stderr: {done.stderr}")
        return done.stdout

    normal = consumer("normal", moved)
    require(normal.encode() == reference_bytes,
            "relocated emulator output differs from the CUDA 13.5 reference")
    header, archive = check_relocation(moved, work / "normal build", old_paths)
    print(f"relocated normal consumer: {ROW_COUNT}/{ROW_COUNT} rows byte-identical")
    print(f"installed header: {header}")
    print(f"linked archive: {archive}")

    # Each control gets its own copied install and a fresh consumer build. The
    # expected differences make a swap that is not actually tested fail loudly.
    control_specs = (
        ("width_swap", WIDTH_NAMES, set(range(1, 5)),
         "width swap caught: 16 component fields across 8 rows"),
        ("kind_swap", KIND_NAMES, {5},
         "kind swap caught: 8 channel-kind fields across 8 rows"),
    )
    for control, names, fields, message in control_specs:
        install = work / f"{control} install"
        shutil.copytree(moved, install)
        mutate_header(install, control)
        actual = consumer(control, install, (moved,))
        found = differences(reference_text, actual)
        expected = expected_changes(names, fields)
        found_fields = {(name, field) for name, field, _, _ in found}
        require(found_fields == expected and len(found) == len(expected),
                f"{control}: expected {sorted(expected)}, got {sorted(found)}")
        print(message)

    print(f"installed_channel_descriptor: PASS ({mode})")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit(
            "usage: python3 check.py NEW_DIRECTORY [Debug|Release] [CUDA_13_5_ROOT]"
        )
    selected_mode = sys.argv[2] if len(sys.argv) >= 3 else "Release"
    if selected_mode not in ("Debug", "Release"):
        raise SystemExit("mode must be Debug or Release")
    selected_root = Path(sys.argv[3]).resolve() if len(sys.argv) == 4 else None
    main(Path(sys.argv[1]).resolve(), selected_mode, selected_root)
