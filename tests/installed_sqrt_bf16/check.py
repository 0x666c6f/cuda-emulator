"""Build and install the library, move the install, and use sqrt_bf16_rn.h from a project that has nothing else.

    python3 -IB tests/installed_sqrt_bf16/check.py NEW_DIRECTORY
    python3 -IB tests/installed_sqrt_bf16/check.py --build BUILD [CONFIG]     with the library of that build, in a temporary directory"""

import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
HEADERS = sorted([str(p.relative_to(ROOT / "emu")) for p in (ROOT / "emu").rglob("*.h")] + ["include/cuda/ptx", "include/nv/target"])  # two have no suffix
NEW = "sqrt_bf16_rn.h"
UNITS = {"host.cpp": {NEW, "arith.h"},
         "kernel.cpp": {NEW, "arith.h", "api.h", "cuda_emu.h", "cuda_builtins.h", "ptx_traps.h", "include/cuda_runtime.h"}}
OWN = {"host.cpp", "kernel.cpp", "words.h"}  # what the consumer may read of its own directory
SIM = "libcuda_emulator_sim.a"
NAN, INF = 0x7FFFFFFF, 0x7F800000


class Refused(Exception):
    pass


def require(true, message):
    if not true:
        raise SystemExit(f"installed_sqrt_bf16: FAIL, {message}")


# ---- what the results must be: exact numbers, and Python's rounding of a fraction, which is to even on a tie

def value(u):
    exponent, fraction = u >> 23 & 255, u & 0x7FFFFF
    return Fraction(fraction + (exponent > 0) * 2**23) * Fraction(2) ** (max(exponent, 1) - 150)


def encoded(places, exponent, width):
    """The bits of places * 2^(max(exponent, 1) - 127 - width). A carry moves on into the exponent by itself."""
    return places + (max(exponent, 1) - 1 << width)


def sqrt(u):
    if u in (0, 1 << 31, INF):
        return u
    if u > INF:
        return NAN
    x = value(u)
    e = 0  # 4^e <= x < 4^(e+1), so that the root is in [2^e, 2^(e+1))
    while Fraction(4) ** e > x:
        e -= 1
    while Fraction(4) ** (e + 1) <= x:
        e += 1
    square = x * Fraction(4) ** (23 - e)  # of the root in places
    half_places = math.isqrt(math.floor(4 * square))  # the root in half places, rounded down
    exact = half_places * half_places == 4 * square
    places = half_places // 2
    if half_places % 2 and not (exact and places % 2 == 0):
        places += 1
    return encoded(places, e + 127, 23)


def bf16(u):
    sign, magnitude = u >> 16 & 0x8000, u & 0x7FFFFFFF
    if magnitude > INF:
        return NAN >> 16
    if magnitude == INF:
        return sign | INF >> 16
    exponent = magnitude >> 23
    return sign | encoded(round(value(magnitude) / Fraction(2) ** (max(exponent, 1) - 134)), exponent, 7)


def boundaries():
    """Standard input of the consumer, and each line that it must write."""
    asked, want, count = [], [], {}
    for line in (HERE / "boundary.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        words = line.split("  ")[0].split()
        name, numbers = words[0], [int(w, 16) for w in words[1:]]
        count[name] = count.get(name, 0) + 1
        if name == "sqrt":
            a, result = numbers
            require(sqrt(a) == result, f"the table is wrong: {line}, not {sqrt(a):08x}")
            op, b, out = "s", 0, (result, 0, 0)
        elif name == "bf16":  # beside another operand, so that the two scalar results differ
            a, result = numbers
            b = a ^ 0x80010000
            require(bf16(a) == result, f"the table is wrong: {line}, not {bf16(a):04x}")
            op, out = "p", (result, bf16(b), result << 16 | bf16(b))
        else:
            require(name == "bf16x2", line)
            a, b, result = numbers
            require(bf16(a) << 16 | bf16(b) == result, f"the table is wrong: {line}")
            op, out = "p", (result >> 16, result & 0xFFFF, result)
        asked.append(f"{op} {a:08x} {b:08x}")
        want.append(f"{asked[-1]} " + " ".join(f"{w:08x}" for w in out))
    return "\n".join(asked) + "\n", want, count


def main(work, built=None, config=""):
    require(ROOT not in work.parents, "the directory is inside the source tree")
    asked, want, count = boundaries()
    work.mkdir()  # never an existing one
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    # No CMAKE_*, CPATH, CXX or CXXFLAGS of the caller, and an empty home.
    clean = {"PATH": os.environ["PATH"], "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"), "LC_ALL": "C"}
    record = {"table": count, "cases": {}}

    def run(step, *command, env={}, text=None):
        done = subprocess.run([str(c) for c in command], cwd=work, env={**clean, **env}, text=True, input=text,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        (work / "logs" / f"{step}.log").write_text(
            f"{env} {shlex.join(map(str, command))}\n{done.stdout}{done.stderr}exit {done.returncode}\n")
        return done

    def must(step, *command, **more):
        done = run(step, *command, **more)
        require(done.returncode == 0, f"{step} returned {done.returncode}\n{done.stdout}{done.stderr}")

    def pins(name, include):
        """The digests of the headers below `include`, for the consumer's configure step."""
        path = work / name
        path.write_text("".join(f"{hashlib.sha256((include / h).read_bytes()).hexdigest()}  {h}\n"
                                for h in HEADERS if (include / h).is_file()))
        return path

    # The library, from a copy of its own files.
    source, build, first = work / "library source", work / "library build", work / "first install"
    if built:  # the library of that build instead, which stays
        must("library-install", "cmake", "--install", built, "--prefix", first, *(["--config", config] if config else []))
    else:
        source.mkdir()
        for name in LIBRARY:
            (shutil.copytree if (ROOT / name).is_dir() else shutil.copy)(ROOT / name, source / name)
        must("library-configure", "cmake", "-G", "Unix Makefiles", "-S", source, "-B", build, "-DBUILD_TESTING=OFF",
             "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={first}")
        must("library-build", "cmake", "--build", build, "--parallel", "1")
        must("library-install", "cmake", "--install", build)

    # Move the install, and remove everything it came from.
    moved = work / "moved install" / "with spaces"
    moved.parent.mkdir()
    first.rename(moved)
    if not built:
        shutil.rmtree(source)
        shutil.rmtree(build)
    for script in moved.rglob("*.cmake"):
        for old in (ROOT, source, built or build, first):
            require(str(old) not in script.read_text(), f"{script.name} names {old}")
    good = pins("headers.sha256", ROOT / "emu")

    def consumer(name, prefix, pinned, options=(), env={}, stray=None):
        """Configures, builds, looks at what was read and linked, and runs. Refused says which step stopped, and why."""
        project, used = work / name / "project", work / name / "build"
        shutil.copytree(HERE / "consumer", project)
        if stray:
            shutil.copy(stray, project)

        def step(what, *command, text=None):
            done = run(f"{name}-{what}", *command, env=env, text=text)
            if done.returncode:
                raise Refused(what, " ".join((done.stdout + done.stderr).split()))
            return done

        step("configure", "cmake", "-G", "Unix Makefiles", "-S", project, "-B", used, f"-DCMAKE_PREFIX_PATH={prefix}",
             f"-DHEADER_PINS={pinned}", *options)
        found = [l for l in (used / "CMakeCache.txt").read_text().splitlines() if l.startswith("cuda_emulator_DIR:")]
        if len(found) != 1 or not found[0].split("=", 1)[1].startswith(f"{prefix}/"):
            raise Refused("package", str(found))
        step("build", "cmake", "--build", used, "--parallel", "1")

        # What the compiler read and what the linker was given, by their own records.
        objects = used / "CMakeFiles" / "consumer.dir"
        include = (prefix / "include" / "cuda-emulator").resolve()
        names = {"/" + h.split("include/", 1)[-1]: include / h for h in HEADERS}  # as an #include has them
        read_of = {}
        for unit, needed in UNITS.items():
            rule = (objects / f"{unit}.o.d").read_text().replace("\\\n", " ")
            read = {(used / f).resolve() for f in shlex.split(rule.split(":", 1)[1])}
            for path in sorted(read):
                # A header of the system with the name of ours is no stand-in when ours was read too: ours may go on to it by #include_next.
                system = Path("/usr") in path.parents and all(h in read for name, h in names.items() if str(path).endswith(name))
                if not (system or include in path.parents or path in {project.resolve() / own for own in OWN}):
                    raise Refused("read", f"{unit} read {path}")
            missed = sorted(h for h in needed if include / h not in read)
            if missed:
                raise Refused("read", f"{unit} did not read the installed {missed}")
            read_of[unit] = sorted(str(p.relative_to(include)) for p in read if include in p.parents)
        linked = [a for a in shlex.split((objects / "link.txt").read_text()) if a.endswith((".a", ".so"))]
        if [(used / a).resolve() for a in linked] != [p.resolve() for p in prefix.rglob(SIM)]:
            raise Refused("link", str(linked))

        said = step("run", used / "consumer", text=asked).stdout.splitlines()
        if not said or not said[0].startswith("library: API 1, ABI 2, "):
            raise Refused("abi", str(said[:1]))
        lines = [f"{way}: {line}" for way in ("host", "grid") for line in want]
        got = [f"{way}: {line}" for way, line in zip(["host"] * len(want) + ["grid"] * (len(said) - 1 - len(want)), said[1:])]
        wrong = [(g, w) for g, w in zip(got, lines) if g != w]
        if wrong or len(got) != len(lines):
            raise Refused("values", f"{len(wrong)} of {len(lines)} lines differ, {len(got)} written, first {wrong[:1]}")
        return {"abi": said[0], "lines": len(got), "read": read_of}

    def passes(name, *arguments, **more):
        try:
            result = consumer(name, *arguments, **more)
        except Refused as stop:
            require(False, f"{name}: {stop}")
        record["cases"][name] = {"result": "MATCH", **result}
        print(f"{name}: MATCH, {result['lines']} lines; {result['abi']}")

    def refused(name, at, reason, *arguments, **more):
        try:
            consumer(name, *arguments, **more)
        except Refused as stop:
            require(stop.args[0] == at and reason in stop.args[1], f"{name} was refused for another reason: {stop}")
            record["cases"][name] = {"result": "REFUSED", "at": at, "reason": reason}
            print(f"{name}: REFUSED at {at}, {reason}")
        else:
            require(False, f"{name} was accepted")

    def changed(name, header=None, old="", new=""):
        """A copy of the moved install, with one text of one header replaced."""
        prefix = work / name / "install"
        shutil.copytree(moved, prefix)
        include = prefix / "include" / "cuda-emulator"
        if header:
            text = (include / header).read_text()
            require(text.count(old) == 1, f"{header} has {old!r} {text.count(old)} times")
            (include / header).write_text(text.replace(old, new))
        return prefix, include

    passes("release", moved, good, ["-DCMAKE_BUILD_TYPE=Release"])
    passes("debug", moved, good, ["-DCMAKE_BUILD_TYPE=Debug", "-DCMAKE_CXX_STANDARD=20"])

    refused("lost_prefix", "configure", 'Could not find a package configuration file provided by "cuda_emulator"', first, good)

    # The source tree is within reach of the compiler in the next three. It must never stand in for the install.
    # Its folder include/ stays out: beside that of the install, one std_abs.h hides the other and nothing compiles.
    reach = str(ROOT / "emu")
    prefix, include = changed("missing")
    (include / NEW).unlink()
    refused("missing", "configure", f"headers: {NEW} is missing", prefix, good, env={"CPLUS_INCLUDE_PATH": reach})
    few = pins("few.sha256", include)
    refused("missing_unpinned", "build", f"{NEW}: No such file", prefix, few)
    refused("fallback", "read", f"host.cpp read {ROOT / 'emu'}/", prefix, few, env={"CPLUS_INCLUDE_PATH": reach})
    refused("shadowed", "read", f"host.cpp read {ROOT / 'emu'}/", moved, good, env={"CPATH": reach})
    refused("stray", "read", f"/project/{NEW}", moved, good, [f"-DCMAKE_CXX_FLAGS=-I'{work / 'stray' / 'project'}'"],
            stray=ROOT / "emu" / NEW)

    # Another header with the same version, API and ABI. The pins see it. Without them only the values do.
    prefix, include = changed("stale", NEW, "+ ((u >> 16) & 1u)", "+ 1u")
    refused("stale", "configure", f"headers: {NEW} is stale", prefix, good)
    refused("stale_unpinned", "values", "lines differ", prefix, pins("stale.sha256", include))
    prefix, include = changed("left_over")
    (include / "old_rn.h").write_text("")
    refused("left_over", "configure", "headers: old_rn.h is left over", prefix, good)

    # Another ABI: of the headers, and of the library behind the right headers.
    prefix, include = changed("old_abi", "api.h", "#define CUDA_EMULATOR_ABI 2", "#define CUDA_EMULATOR_ABI 1")
    refused("old_abi", "configure", "headers: api.h is stale", prefix, good)
    old = pins("old_abi.sha256", include)
    refused("old_abi_unpinned", "build", "these headers are not of API 1 and ABI 2", prefix, old)
    mixed, _ = changed("old_library")
    shutil.copy(ROOT / "emu" / "api.cpp", work / "old_abi")  # away from the api.h beside it
    must("old_library-compile", "c++", "-std=gnu++17", "-O2", "-I", include, "-I", include / "include", "-c",
         work / "old_abi" / "api.cpp", "-o", work / "old_abi" / "api.cpp.o")
    must("old_library-archive", "ar", "r", next(mixed.rglob(SIM)), work / "old_abi" / "api.cpp.o")
    refused("old_library", "run", "the library was built with other headers", mixed, good)

    (work / "result.json").write_text(json.dumps(record, indent=1) + "\n")
    kinds = [c["result"] for c in record["cases"].values()]
    print(f"installed_sqrt_bf16: {kinds.count('MATCH')} consumers match, {kinds.count('REFUSED')} controls refused")


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--build":
        with tempfile.TemporaryDirectory() as folder:
            main(Path(folder).resolve() / "work", Path(sys.argv[2]).resolve(strict=True), *sys.argv[3:])
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit("usage: python3 check.py NEW_DIRECTORY | --build BUILD [CONFIG]")
