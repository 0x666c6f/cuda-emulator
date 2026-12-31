#!/usr/bin/env python3
"""Check the installed external semaphore signal parameters ABI."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

KIT = Path(__file__).resolve().parent
NAME = "CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS"
HOST_KEYS = {
    "pointer_size", "size_t_size", "int_size", "uint_size",
    "ulonglong_size", "uchar_size",
}
REQUIRED_KEYS = {
    "size", "align", "params", "flags", "reserved", "params_size",
    "fence", "fence_value", "nvSciSync", "nvSciSync_fence",
    "nvSciSync_reserved", "keyedMutex", "keyedMutex_key", "params_reserved",
    "fence_size", "fence_value_size", "nvSciSync_size",
    "nvSciSync_fence_size", "nvSciSync_reserved_size", "keyedMutex_size",
    "keyedMutex_key_size", "params_reserved_size",
    "params_reserved_element_size", "flags_size", "reserved_size",
    "reserved_element_size",
}


def run(command, check=True):
    command = [str(part) for part in command]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if check and result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stdout}{result.stderr}"
        )
    return result


def check_dependency(deps, header):
    header = header.resolve()
    if str(header) not in deps.read_text():
        raise RuntimeError(f"dependency file does not name {header}: {deps}")


def compile_c(cc, source, include, obj, deps):
    obj.parent.mkdir(parents=True, exist_ok=True)
    run([
        cc, "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I", include, "-MMD", "-MF", deps, "-c", source, "-o", obj,
    ])
    check_dependency(deps, include / "cuda.h")


def compile_cxx(cxx, source, include, obj, deps):
    obj.parent.mkdir(parents=True, exist_ok=True)
    run([
        cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-I", include, "-MMD", "-MF", deps, "-c", source, "-o", obj,
    ])
    check_dependency(deps, include / "cuda.h")


def build_probes(cc, cxx, include, work):
    work.mkdir(parents=True, exist_ok=True)
    compile_c(cc, KIT / "abi_probe.c", include, work / "abi-c.o", work / "abi-c.d")
    compile_cxx(cxx, KIT / "abi_probe.cpp", include, work / "abi-cpp.o", work / "abi-cpp.d")
    c_exe = work / "abi-c"
    cpp_exe = work / "abi-cpp"
    run([cc, work / "abi-c.o", "-o", c_exe])
    run([cxx, work / "abi-cpp.o", "-o", cpp_exe])
    return c_exe, cpp_exe


def parse_abi(text):
    host = None
    row = None
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        values = {}
        for field in fields[1:]:
            key, separator, value = field.partition("=")
            if not separator or key in values:
                raise ValueError(f"malformed or duplicate ABI field: {field}")
            values[key] = int(value)
        if fields[0] == "host":
            if host is not None:
                raise ValueError("duplicate host ABI row")
            host = values
        elif fields[0] == NAME:
            if row is not None:
                raise ValueError("duplicate descriptor ABI row")
            row = values
        else:
            raise ValueError(f"unexpected ABI row {fields[0]}")
    if host is None or row is None:
        raise ValueError(f"incomplete ABI output: {text}")
    if not HOST_KEYS <= host.keys():
        raise ValueError(f"incomplete host ABI row: {host}")
    if not REQUIRED_KEYS <= row.keys():
        raise ValueError(f"incomplete descriptor ABI row: {row}")
    return host, row


def compare_rows(actual, expected, label):
    errors = []
    for key in sorted(set(actual) | set(expected)):
        if actual.get(key) != expected.get(key):
            errors.append(
                f"{label}.{key}: actual {actual.get(key, '<missing>')}, "
                f"expected {expected.get(key, '<missing>')}"
            )
    return errors


def compare_abi(actual_host, actual, expected_host, expected, label):
    errors = compare_rows(actual_host, expected_host, f"{label}.host")
    errors += compare_rows(actual, expected, f"{label}.{NAME}")
    return errors


def build_reference(cc, cxx, cuda_include, work):
    c_exe, cpp_exe = build_probes(cc, cxx, cuda_include, work)
    c_host, c_row = parse_abi(run([c_exe]).stdout)
    cpp_host, cpp_row = parse_abi(run([cpp_exe]).stdout)
    errors = compare_abi(
        c_host, c_row, cpp_host, cpp_row, "CUDA C11 versus C++17",
    )
    return {
        "host": c_host,
        "row": c_row,
        "c": {"host": c_host, "row": c_row},
        "cpp": {"host": cpp_host, "row": cpp_row},
        "errors": errors,
    }


def evaluate(cc, cxx, include, reference, work):
    work.mkdir(parents=True, exist_ok=True)
    c_exe, cpp_exe = build_probes(cc, cxx, include, work)
    c_host, c_row = parse_abi(run([c_exe]).stdout)
    cpp_host, cpp_row = parse_abi(run([cpp_exe]).stdout)
    errors = compare_abi(
        c_host, c_row, reference["host"], reference["row"],
        "installed C11 versus CUDA",
    )
    errors += compare_abi(
        cpp_host, cpp_row, reference["host"], reference["row"],
        "installed C++17 versus CUDA",
    )
    errors += compare_abi(
        c_host, c_row, cpp_host, cpp_row, "installed C11 versus C++17",
    )
    return {
        "errors": errors,
        "c": {"host": c_host, "row": c_row},
        "cpp": {"host": cpp_host, "row": cpp_row},
    }


def has_declaration(text):
    pattern = rf"\b(?:typedef\s+)?struct\s+{re.escape(NAME)}_st\s*\{{"
    return re.search(pattern, text) is not None


def mutate_prefix(prefix, destination, old, new):
    shutil.copytree(prefix, destination)
    header = destination / "include/cuda-emulator/include/cuda.h"
    text = header.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"injection site is not unique in {header}")
    header.write_text(text.replace(old, new))
    return header.parent


def format_report(host, row):
    host_text = " ".join(f"{key}={value}" for key, value in host.items())
    type_text = " ".join(f"{key}={value}" for key, value in row.items())
    return f"host({host_text}) {NAME}({type_text})"


def main():
    if len(sys.argv) != 4:
        raise SystemExit(f"usage: {sys.argv[0]} PREFIX CUDA13_INCLUDE RESULTS")
    prefix, cuda_include, output = (Path(value).resolve() for value in sys.argv[1:])
    include = prefix / "include/cuda-emulator/include"
    installed_header = include / "cuda.h"
    if not installed_header.is_file():
        raise RuntimeError(f"missing installed cuda.h in {include}")
    if not (cuda_include / "cuda.h").is_file() or not (cuda_include / "driver_types.h").is_file():
        raise RuntimeError(f"missing CUDA headers in {cuda_include}")
    if "#define CUDA_VERSION 13050" not in (cuda_include / "cuda.h").read_text():
        raise RuntimeError(f"not CUDA 13.5 headers: {cuda_include}")
    if sys.byteorder != "little":
        raise RuntimeError("this fixture requires a little-endian host ABI")

    cc = os.environ.get("CC", "cc")
    cxx = os.environ.get("CXX", "c++")
    work = output / "work"
    work.mkdir(parents=True)
    reference = build_reference(cc, cxx, cuda_include, work / "reference")
    if reference["errors"]:
        for error in reference["errors"]:
            print(f"CUDA reference mismatch: {error}", file=sys.stderr)
        raise RuntimeError("CUDA 13.5 C11 and C++17 reference probes disagree")
    print("CUDA 13.5 reference: " + format_report(reference["host"], reference["row"]))

    installed_text = installed_header.read_text()
    missing = [] if has_declaration(installed_text) else [NAME]
    if missing:
        errors = [f"{NAME}: required declaration absent from installed cuda.h"]
        print("baseline GAP: missing declarations: " + ", ".join(missing))
        print("source and relocated baseline headers are unchanged")
        report = {
            "result": "GAP",
            "gap": True,
            "gap_only": True,
            "missing_declarations": missing,
            "baseline": {
                "installed_header": str(installed_header),
                "missing_declarations": missing,
                "errors": errors,
            },
            "reference": {"host": reference["host"], "type": reference["row"]},
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print("RESULT: GAP (baseline declaration gap; not a pass)")
        print(f"evidence: {output / 'result.json'}")
        return 1

    print(f"baseline: {NAME} declaration is present")
    nominal = evaluate(cc, cxx, include, reference, work / "nominal")
    print("functional C11: " + format_report(nominal["c"]["host"], nominal["c"]["row"]))
    print("functional C++17: " + format_report(nominal["cpp"]["host"], nominal["cpp"]["row"]))
    print("CUDA 13.5: " + format_report(reference["host"], reference["row"]))
    if nominal["errors"]:
        print("nominal ABI mismatches:")
        for error in nominal["errors"]:
            print(f"  {error}")
    else:
        print("nominal: relocated C11/C++17 declarations match CUDA 13.5")

    old = (
        "    unsigned int reserved[12];\n"
        "  } params;\n"
        "  unsigned int flags;\n"
        "  unsigned int reserved[16];"
    )
    new = (
        "    unsigned int reserved[12];\n"
        "  } params;\n"
        "  unsigned char injected_padding[4];\n"
        "  unsigned int flags;\n"
        "  unsigned int reserved[16];"
    )
    required = (f"{NAME}.flags", f"{NAME}.reserved")
    mutated = mutate_prefix(prefix, output / "signal-wrong-offset-prefix", old, new)
    control = evaluate(cc, cxx, mutated, reference, work / "signal-wrong-offset")
    control_errors = control["errors"]
    control_text = "\n".join(control_errors)
    absent = [token for token in required if token not in control_text]
    control_passed = bool(control_errors) and not absent
    control_results = [{
        "name": "signal-wrong-offset",
        "passed": control_passed,
        "required": list(required),
        "errors": control_errors,
    }]
    if control_passed:
        print(f"signal-wrong-offset control: rejected ({next(error for error in control_errors if required[0] in error)})")
    else:
        print("signal-wrong-offset control: NOT rejected for the required reason")
        for error in control_errors:
            print(f"  {error}")

    result = "PASS" if not nominal["errors"] and control_passed else "FAIL"
    report = {
        "result": result,
        "gap": False,
        "gap_only": False,
        "missing_declarations": [],
        "functional_prefix": "relocated",
        "baseline": {
            "installed_header": str(installed_header),
            "missing_declarations": [],
            "errors": [],
        },
        "reference": {"host": reference["host"], "type": reference["row"]},
        "nominal": nominal,
        "controls": control_results,
    }
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    suffix = "" if result == "PASS" else " (ABI or control failure)"
    print(f"RESULT: {result}{suffix}")
    print(f"evidence: {output / 'result.json'}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
