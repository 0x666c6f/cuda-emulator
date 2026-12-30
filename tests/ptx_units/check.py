# SPDX-License-Identifier: Apache-2.0
"""Compile a complete pinned CUDA file and replay all four router kernels."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GOLD = json.loads((HERE / "gb10.json").read_text())


def check(ok, text):
    if not ok:
        sys.exit(text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(program, work, options, *extra, output):
    base = [
        options.cxx,
        "-std=c++17",
        "-O" + options.optimization,
        "-fno-extern-tls-init",
        "-U_FORTIFY_SOURCE",
        "-ffp-contract=off",
        "-ffunction-sections",
        "-fdata-sections",
        "-fno-strict-aliasing",
        "-pthread",
        "-I",
        ROOT / "emu",
        "-I",
        ROOT / "emu" / "include",
        "-I",
        options.fixture / "kernels",
        "-I",
        options.fixture / "include",
    ]
    return [*base, program, *extra, "-o", work / output]


def preprocess(file, work, options, *defines):
    output = work / "original.ii"
    args = command(file, work, options, *defines, output=output)
    # Force the language before the file name. The .cu source stays intact.
    at = args.index(file)
    args[at:at] = [
        "-x",
        "c++",
        "-E",
        "-P",
        "-include",
        "nvcc.h",
        "-D__CUDA_ARCH_SPECIFIC__=1210",
        "-DCUDA_EMULATOR_TRANSLATE_PTX",
    ]
    subprocess.run(args, cwd=work, check=True, timeout=180)
    return output


def lower(work, raw):
    dest = work / "translated.ii"
    report = work / "instructions.json"
    subprocess.run(
        [
            sys.executable,
            "-IB",
            ROOT / "tools/inline_ptx.py",
            raw,
            "-o",
            dest,
            "--report",
            report,
            "--strict",
        ],
        cwd=work,
        check=True,
        timeout=180,
    )
    data = json.loads(report.read_text())
    check(not data["refused"], "refused assembly")
    return dest, data["lowered"]


def direct(work, options):
    src = HERE / "direct.cu"
    check(digest(src) == GOLD["direct"]["source"], "direct probe changed")
    raw = work / "bindings.ii"
    args = command(src, work, options, output=raw)
    at = args.index(src)
    args[at:at] = ["-x", "c++", "-E", "-P", "-DCUDA_EMULATOR_TRANSLATE_PTX", "-DCUDA_EMU_CORE_TYPES_ONLY"]
    subprocess.run(args, cwd=work, check=True, timeout=180)
    translated, mix = lower(work, raw)
    check(sum(mix.values()) == 6, "copy inventory changed")
    check(
        translated.read_text().count("::emu::ptx::SharedInput{") == 4,
        "missing known destination",
    )
    exe = work / "bindings"
    subprocess.run(
        command(translated, work, options, options.lib, "-latomic", output=exe),
        cwd=work,
        check=True,
        timeout=240,
    )
    out = subprocess.check_output([exe], cwd=work, timeout=180)
    check(
        len(out) == 1048576
        and hashlib.sha256(out).hexdigest() == GOLD["direct"]["gb10"],
        "direct operand mismatch",
    )
    control = subprocess.run(
        [exe, "wrong"],
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    check(
        control.returncode
        and b"cp.async: direct destination outside" in control.stderr,
        "high word fault survived",
    )
    # Only the exact conversion is eligible. A trailing arithmetic
    # expression is a raw PTX register, even if it ends in a call.
    before = raw.read_text()
    expr = "(uint32_t)__cvta_generic_to_shared(at(section, hits))"
    check(before.count(expr) == 1, "direct call disappeared")
    for suffix in [" + addr()", " ^ 32u", " + (0u)", " ? x() : g()"]:
        raw.write_text(before.replace(expr, expr + suffix))
        edited, _ = lower(work, raw)
        check(
            edited.read_text().count("::emu::ptx::SharedInput{") == 3,
            "post-cast value reinterpreted",
        )
    print(
        "384 low-word aliases, 8192 lanes and 4 side effects per lane, all GB10 bytes, refusal and expression controls passed"
    )


def inventory(work, options):
    """Report separate preprocessor, lowering and host compilation outcomes."""
    cases = [k for k in GOLD["fixture"] if k.endswith(".cu")]
    counts = collections.Counter()
    compiled = 0
    for name in sorted(cases):
        raw = preprocess(
            options.fixture / name,
            work,
            options,
            "-include",
            "launch_ex.h",
            "-include",
            "ptx_traps.h",
        )
        path, mix = lower(work, raw)
        counts.update(mix)
        obj = work / "kernel.o"
        cmd = command(path, work, options, "-c", output=obj)
        result = subprocess.run(
            cmd, check=False, cwd=work, stderr=subprocess.PIPE, timeout=240, text=True
        )
        if result.returncode:
            print(name, "host compilation failed")
            print(result.stderr, file=sys.stderr)
        else:
            check(obj.stat().st_size > 0, "missing object")
            compiled += 1
            print(name, "complete")
    print(
        len(cases),
        "translated",
        compiled,
        "objects",
        sum(counts.values()),
        "sites",
        len(counts),
        "spellings",
    )
    check(
        len(cases) == 26 and sum(counts.values()) == 761 and len(counts) == 40,
        "PTX inventory changed",
    )
    if options.require_all:
        check(compiled == len(cases), "one or more host objects missing")


def replay(work, options):
    router = HERE / "router.cu"
    check(digest(router) == GOLD["harness"], "harness changed")
    for mode in (2, 1, 0):
        raw = preprocess(
            router, work, options, *([] if mode == 2 else [f"-DSPK_L2HINT_K05={mode}"])
        )
        for wrong in [False, True] if mode == 2 else [False]:
            if wrong:
                pattern = "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}"
                text = raw.read_text()
                check(text.count(pattern) == 1, "missing vector instruction")
                raw.write_text(
                    text.replace(pattern, pattern.replace("%0, %1", "%1, %0"))
                )
            translated, mix = lower(work, raw)
            check(mix == GOLD["instructions"], "instruction inventory mismatch")
            exe = work / "router"
            args = command(
                translated,
                work,
                options,
                "-Wl,--gc-sections",
                options.lib,
                "-latomic",
                output=exe,
            )
            subprocess.run(args, cwd=work, check=True, timeout=240)
            for run in ("first", "second"):
                path = work / f"{mode}-{run}-{wrong}"
                path.mkdir()
                cmd = [exe] + (["--holdout"] if run == "second" else [])
                proc = subprocess.run(
                    cmd, cwd=path, timeout=240, stdout=subprocess.PIPE, text=True
                )
                if wrong:
                    # An incorrect instruction must produce data, and the two
                    # independently computed logit buffers must disagree.
                    check(
                        proc.returncode == 9
                        and (path / "router.out").stat().st_size > 0,
                        "bad register order did not trigger the two-path check",
                    )
                    print(run, "swapped vector registers detected")
                    continue
                proc.check_returncode()
                check(len(proc.stdout.splitlines()) == 10, "incomplete shape suite")
                for name, reference in GOLD[run].items():
                    data = path / name
                    check(
                        data.stat().st_size == reference["bytes"]
                        and digest(data) == reference["sha256"],
                        f"GB10 mismatch for hint {mode}, {run}, {name}",
                    )
                print(run, "hint", mode, "10 shapes, all words match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cxx")
    parser.add_argument("lib", type=Path)
    parser.add_argument("optimization", choices=("0", "1", "2", "3"))
    parser.add_argument("fixture", type=Path, nargs="?")
    parser.add_argument(
        "--inventory", action="store_true", help="report the whole corpus separately"
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="also require all whole-file host objects",
    )
    args = parser.parse_args()
    if args.fixture is None:
        check(
            not args.inventory and not args.require_all,
            "inventory requires the pinned fixture",
        )
        args.fixture = HERE
        args.lib = args.lib.resolve()
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            direct(Path(tmp), args)
        return
    args.fixture = args.fixture.resolve()
    args.lib = args.lib.resolve()
    for name, expected in GOLD["fixture"].items():
        check(digest(args.fixture / name) == expected, "fixture file changed: " + name)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        if args.inventory or args.require_all:
            inventory(Path(tmp), args)
        else:
            replay(Path(tmp), args)


if __name__ == "__main__":
    main()
