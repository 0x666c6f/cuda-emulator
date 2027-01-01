# SPDX-License-Identifier: Apache-2.0
"""Release replay of the frozen GB10 sweep, its one-bit controls, and an installed package.

    check.py replay CXX
    check.py faults CXX
    check.py installed CMAKE CXX BUILD CONFIG
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUT = HERE / "sweep.in"
REFERENCE = HERE / "sweep.gb10"


def invoke(command, cwd, env):
    result = subprocess.run([str(part) for part in command], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return result


def require(result, description):
    if result.returncode:
        sys.exit(f"{description} failed ({result.returncode})\n{result.stdout}")
    return result.stdout


def counts(output):
    found = re.findall(r"^(expm1f|erff) mismatches: (\d+)$", output, re.MULTILINE)
    if len(found) != 2:
        sys.exit(f"probe did not report both mismatch counts\n{output}")
    return {name: int(value) for name, value in found}


def replay(cxx, include, work, name="probe", other=None):
    output = work / name
    command = [cxx, "-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=off"]
    paths = [include] + ([other, other / "include"] if other else []) + [include / "include"]
    for path in paths:
        command.append(f"-I{path}")
    command += [HERE / "probe.cpp", "-o", output]
    env = os.environ.copy()
    for variable in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"):
        env.pop(variable, None)
    require(invoke(command, work, env), f"compiling {name}")
    result = invoke([output, INPUT, REFERENCE], work, env)
    print(result.stdout, end="")
    return result.returncode, counts(result.stdout)


def check_replay(cxx):
    with tempfile.TemporaryDirectory(prefix="device-math-expm1-erf-") as folder:
        code, got = replay(cxx, ROOT / "emu", Path(folder))
        if code or got != {"expm1f": 0, "erff": 0}:
            sys.exit(f"the GB10 replay has mismatches: {got}")
    return 0


def check_faults(cxx):
    with tempfile.TemporaryDirectory(prefix="device-math-expm1-erf-faults-") as folder:
        work = Path(folder)
        code, got = replay(cxx, ROOT / "emu", work, "normal")
        if code or got != {"expm1f": 0, "erff": 0}:
            sys.exit(f"the normal control has mismatches: {got}")
        cases = (
            ("expm1", "return big ? add(v, v) : v;",
             "return bits<float>(bits<uint32_t>(big ? add(v, v) : v) ^ 1u);"),
            ("erf", "return signed_as(x, sub(1.0f, unit_ex2(neg(abs(t)))));",
             "return bits<float>(bits<uint32_t>(signed_as(x, sub(1.0f, unit_ex2(neg(abs(t)))))) ^ 1u);"),
        )
        original = (ROOT / "emu" / "device_math.h").read_text()
        for name, old, new in cases:
            if original.count(old) != 1:
                sys.exit(f"{name}: the mutation control's place is not unique")
            mutated = work / f"{name}-header"
            mutated.mkdir()
            (mutated / "device_math.h").write_text(original.replace(old, new))
            code, got = replay(cxx, mutated, work, name, ROOT / "emu")
            target, other = f"{name}f", "erff" if name == "expm1" else "expm1f"
            if code == 0 or got[target] == 0 or got[other] != 0:
                sys.exit(f"{name}: one-ulp header mutation was not rejected as expected: {got}")
    print("both one-ulp header mutation controls were rejected")
    return 0


def check_installed(cmake, cxx, build, config):
    with tempfile.TemporaryDirectory(prefix="device-math-expm1-erf-installed-") as folder:
        work = Path(folder)
        first = work / "first"
        moved = work / "moved package"
        command = [cmake, "--install", build, "--prefix", first]
        if config:
            command += ["--config", config]
        require(invoke(command, work, os.environ.copy()), "installing the package")
        shutil.move(first, moved)
        headers = list(moved.rglob("device_math.h"))
        if len(headers) != 1:
            sys.exit(f"expected one installed device_math.h, found {len(headers)}")
        include = headers[0].parent
        code, got = replay(cxx, include, work, "installed")
        if code or got != {"expm1f": 0, "erff": 0}:
            sys.exit(f"the installed GB10 replay has mismatches: {got}")
    return 0


def main(argv):
    if len(argv) == 3 and argv[1] == "replay":
        return check_replay(argv[2])
    if len(argv) == 3 and argv[1] == "faults":
        return check_faults(argv[2])
    if len(argv) == 6 and argv[1] == "installed":
        return check_installed(*argv[2:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
