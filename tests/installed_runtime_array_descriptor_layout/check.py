#!/usr/bin/env python3
"""Compile-only CUDA 13.5 Runtime array-descriptor ABI checks."""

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
ASSERTION_COUNT = 64
REFERENCE_ASSERTION_COUNT = 32


class Failure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failure(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enum_channel_names(text, label):
    match = re.search(
        r"enum(?:\s+__device_builtin__)?\s+cudaChannelFormatKind\s*\{(.*?)\}\s*;",
        text,
        re.DOTALL,
    )
    require(match is not None, f"cannot find {label} cudaChannelFormatKind declaration")
    return re.findall(r"\b(cudaChannelFormatKind[A-Za-z0-9_]+)\s*=", match.group(1))


def declaration_gap_audit(cuda_driver, installed_include):
    """Record gaps; never repair them or count them as supported layouts."""
    texture_path = installed_include / "texture_types.h"
    require(texture_path.is_file(), f"missing installed texture_types.h: {texture_path}")
    texture = texture_path.read_text()
    emulator_text = "\n".join(
        path.read_text() for path in sorted(installed_include.rglob("*.h"))
    )
    gaps = []

    view_forward = "struct cudaResourceViewDesc;" in texture
    view_definition = re.search(
        r"\bstruct\s+cudaResourceViewDesc\s*\{", texture
    ) is not None
    if view_forward and not view_definition:
        gaps.append({
            "name": "cudaResourceViewDesc",
            "kind": "forward declaration only",
            "detail": "The emulator declares the pointer type but not the CUDA 13.5 structure definition.",
        })

    for name in ("cudaArraySparseProperties", "cudaArrayMemoryRequirements"):
        if re.search(rf"\bstruct\s+{name}\b", emulator_text) is None:
            gaps.append({
                "name": name,
                "kind": "declaration absent",
                "detail": f"The emulator has no {name} declaration; its layout is not claimed.",
            })

    cuda_names = enum_channel_names(cuda_driver, "CUDA 13.5")
    emulator_names = enum_channel_names(emulator_text, "emulator")
    missing = [name for name in cuda_names if name not in emulator_names]
    if missing:
        gaps.append({
            "name": "cudaChannelFormatKind",
            "kind": "incomplete enumerator declaration",
            "detail": f"CUDA 13.5 has {len(cuda_names)} enumerators; the emulator has {len(emulator_names)}.",
            "missing_enumerators": missing,
        })

    return gaps, {
        "cuda_channel_kind_count": len(cuda_names),
        "emulator_channel_kind_count": len(emulator_names),
        "missing_channel_kind_count": len(missing),
        "missing_channel_kind_enumerators": missing,
        "emulator_texture_header": str(texture_path),
        "emulator_texture_header_sha256": sha256(texture_path),
    }


def check_relocation(prefix, consumer_build, old_paths):
    """Check that an object-only consumer read the moved installed header."""
    headers = list(prefix.rglob("texture_types.h"))
    archives = list(prefix.rglob("libcuda_emulator*.a"))
    require(len(headers) == 1 and archives,
            "could not identify the installed texture header and emulator archives")
    for script in prefix.rglob("*.cmake"):
        text = script.read_text()
        for old in old_paths:
            require(str(old) not in text,
                    f"{script.name} retains an original prefix: {old}")

    objects = consumer_build / "CMakeFiles" / "normal.dir"
    dependencies_path = objects / "abi.cpp.o.d"
    flags_path = objects / "flags.make"
    require(dependencies_path.is_file() and flags_path.is_file(),
            f"missing object compile metadata below {objects}")
    dependencies = (dependencies_path.read_text()
                    .replace("\\\n", " ").replace("\\ ", " "))
    flags = flags_path.read_text().replace("\\ ", " ")
    require(str(headers[0]) in dependencies,
            "consumer did not read the relocated texture_types.h")
    require(str(prefix) in flags, "consumer flags do not contain the relocated prefix")
    for old in old_paths:
        require(str(old) not in dependencies and str(old) not in flags,
                f"consumer retains an original library path: {old}")
    require(not (objects / "link.txt").exists(),
            "object-only consumer unexpectedly generated a link step")
    return headers[0], archives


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
        "assertions": {
            "supported": ASSERTION_COUNT,
            "cuda_reference_gaps": REFERENCE_ASSERTION_COUNT,
        },
        "cuda_reference": {},
        "declaration_gaps": [],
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
        gap_source = (CONSUMER / "reference_gaps.cpp").read_text()
        require(abi_source.count("static_assert(") == ASSERTION_COUNT,
                "the supported ABI source does not contain the expected assertions")
        require(gap_source.count("static_assert(") == REFERENCE_ASSERTION_COUNT,
                "the CUDA gap source does not contain the expected assertions")

        cuda_include = cuda_root / "include"
        cuda_driver = cuda_include / "driver_types.h"
        cuda_texture = cuda_include / "texture_types.h"
        cuda_cuda = cuda_include / "cuda.h"
        require(cuda_driver.is_file() and cuda_texture.is_file() and cuda_cuda.is_file(),
                f"missing CUDA 13.5 headers below {cuda_include}")
        require("#define CUDA_VERSION 13050" in cuda_cuda.read_text(),
                f"not CUDA 13.5 headers: {cuda_root}")
        require(re.search(r"#define\s+CUDART_VERSION\s+13050\b",
                          (cuda_include / "cuda_runtime_api.h").read_text()) is not None,
                f"not CUDA Runtime 13.5 headers: {cuda_root}")

        # Compile the identical supported-layout source against CUDA 13.5.  The
        # second source is reference-only because the emulator lacks these types.
        for name, source, count in (
            ("supported", CONSUMER / "abi.cpp", ASSERTION_COUNT),
            ("gaps", CONSUMER / "reference_gaps.cpp", REFERENCE_ASSERTION_COUNT),
        ):
            obj = work / f"cuda-{name}.o"
            run(f"cuda-{name}-build",
                ("c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 f"-I{cuda_include}", "-c", source, "-o", obj))
            require(obj.is_file() and obj.stat().st_size > 0,
                    f"CUDA {name} reference did not produce an object")
            record["cuda_reference"][name] = {
                "object": str(obj),
                "assertions": count,
                "sha256": sha256(obj),
            }
        record["cuda_reference"].update({
            "root": str(cuda_root),
            "include": str(cuda_include),
            "driver_types_sha256": sha256(cuda_driver),
            "texture_types_sha256": sha256(cuda_texture),
        })
        save()
        print(f"CUDA 13.5 reference: {ASSERTION_COUNT} supported and "
              f"{REFERENCE_ASSERTION_COUNT} gap assertions passed")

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
            header, archives = check_relocation(
                install, consumer_build, old_paths + tuple(extra_old_paths)
            )
            if expected_rc == 0:
                require((consumer_build / "CMakeFiles" / "normal.dir" /
                         "abi.cpp.o").is_file(),
                        f"{name}: object library did not produce abi.cpp.o")
            return done, header, archives

        _, header, archives = consumer("normal", moved)
        record["nominal"] = {
            "header": str(header),
            "header_sha256": sha256(header),
            "archives": [str(path) for path in archives],
            "assertions": ASSERTION_COUNT,
            "link_step": False,
        }
        save()
        print(f"relocated normal consumer: {ASSERTION_COUNT}/{ASSERTION_COUNT} assertions passed")
        print(f"installed header: {header}")
        print("object-only consumer: no link step")

        gaps, gap_counts = declaration_gap_audit(
            (cuda_include / "driver_types.h").read_text(),
            header.parent,
        )
        record["declaration_gaps"] = gaps
        record["declaration_gap_counts"] = gap_counts
        record["declaration_gap_note"] = (
            "The supported-layout pass is limited to cudaChannelFormatDesc and "
            "cudaResourceDesc. The gaps found are recorded, not repaired or "
            "counted as ABI matches."
        )
        save()
        for gap in gaps:
            print(f"declaration gap: {gap['name']}: {gap['detail']}")

        # Mutate only a private copy of the installed header.  Changing the three
        # pitch-2D dimensions from size_t to unsigned int must be caught by both
        # offset and type assertions, not by an unrelated compile error.
        mutated = work / "wrong-field-size install"
        shutil.copytree(moved, mutated)
        mutated_header = mutated / "include" / "cuda-emulator" / "include" / "texture_types.h"
        original = mutated_header.read_text()
        old = "size_t width, height, pitchInBytes;"
        require(original.count(old) == 1,
                "wrong-field-size mutation site is not unique")
        changed = original.replace(old, "unsigned int width, height, pitchInBytes;", 1)
        require(changed != original, "failed to inject wrong-field-size control")
        mutated_header.write_text(changed)
        done, _, _ = consumer(
            "wrong-field-size", mutated, (moved,), expected_rc=None
        )
        output = done.stdout
        require("static assertion failed" in output and
                "pitch 2D width offset" in output and
                "pitch 2D width type" in output,
                f"wrong-field-size control failed for an unexpected reason\n{output}")
        record["controls"]["wrong_field_size"] = {
            "returncode": done.returncode,
            "required_assertions": ["pitch 2D width offset", "pitch 2D width type"],
            "detected": True,
            "mutation": "pitch2D width/height/pitchInBytes: size_t -> unsigned int",
        }
        save()
        print("wrong-field-size control caught: pitch 2D width offset and type")

        record["status"] = "passed"
        record["supported_layout_result"] = "passed"
        record["declaration_gap_result"] = "recorded"
        save()
        print("installed_runtime_array_descriptor_layout: PASS "
              f"({mode}; supported layout passed; declaration gaps recorded)")
        return 0
    except Failure as error:
        record["status"] = "failed"
        record["errors"].append(str(error))
        save()
        print(f"installed_runtime_array_descriptor_layout: FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        record["status"] = "error"
        record["errors"].append(f"{type(error).__name__}: {error}")
        record["traceback"] = traceback.format_exc()
        save()
        print(f"installed_runtime_array_descriptor_layout: ERROR: {error}", file=sys.stderr)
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
