"""Build and install the library, move the install, and use it from a project that has nothing else."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
UNITS = ("reverse.cpp", "pairs.cpp")
ARCHIVES = ("libcuda_emulator_device_error_text.a", "libcuda_emulator_races.a", "libcuda_emulator_sim.a")  # the consumer links the last one alone
HEADERS = ("api.h", "cuda_emu.h", "cuda_builtins.h", "include/cuda_runtime.h")

NOT_FOUND = 'Could not find a package configuration file provided by "cuda_emulator"'

# The input is the 256 byte values in order, four to a word, 32 words to a block.
SEQUENCE = bytes(range(256))
REVERSED = b"".join(SEQUENCE[i : i + 4] for i in (*range(124, -1, -4), *range(252, 127, -4)))
PAIRS = b"".join(SEQUENCE[i : i + 8] for i in (*range(120, -1, -8), *range(248, 127, -8)))
GUARD = b"\xee" * 64


def arena(middle, last):
    return GUARD + SEQUENCE + GUARD + middle + GUARD + last + GUARD


BEFORE = arena(b"\xee" * 256, b"\xee" * 256)
AFTER = arena(REVERSED, PAIRS)


def require(true, message):
    if not true:
        raise SystemExit(f"relocated_import: FAIL, {message}")


def cached(build, name):
    lines = (build / "CMakeCache.txt").read_text().splitlines()
    return next((line.split("=", 1)[1] for line in lines if line.startswith(f"{name}:")), None)


def main(work, built=None, config=""):
    work.mkdir()  # never an existing one
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    # No CMAKE_*, CPATH, CXX or CXXFLAGS of the caller, and an empty home.
    env = {"PATH": os.environ["PATH"], "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"), "LC_ALL": "C"}

    def run(step, *command, fails=False):
        done = subprocess.run([str(c) for c in command], cwd=work, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (work / "logs" / f"{step}.log").write_text(f"{shlex.join(map(str, command))}\n{done.stdout}exit {done.returncode}\n")
        require((done.returncode != 0) == fails, f"{step} returned {done.returncode}\n{done.stdout}")
        return done.stdout

    def configure(step, source, build, *options, **expect):
        return run(step, "cmake", "-G", "Unix Makefiles", "-S", source, "-B", build, *options, **expect)

    # The library, from a copy of its own files.
    source, build, first = work / "library source", work / "library build", work / "first install"
    if built:  # the library of that build instead, which stays
        run("library-install", "cmake", "--install", built, "--prefix", first, *(["--config", config] if config else []))
    else:
        source.mkdir()
        for name in LIBRARY:
            (shutil.copytree if (ROOT / name).is_dir() else shutil.copy)(ROOT / name, source / name)
        configure("library-configure", source, build, "-DBUILD_TESTING=OFF", f"-DCMAKE_INSTALL_PREFIX={first}")
        run("library-build", "cmake", "--build", build, "--parallel", "1")
        run("library-install", "cmake", "--install", build)

    # Move the install, and remove everything it came from.
    moved = work / "moved install" / "with spaces"
    moved.parent.mkdir()
    first.rename(moved)
    if not built:
        shutil.rmtree(source)
        shutil.rmtree(build)
    configs = list(moved.rglob("cuda_emulator-config.cmake"))
    archives = sorted(moved.rglob("*.a"))
    require(len(configs) == 1 and tuple(a.name for a in archives) == ARCHIVES, f"the install has {configs} and {archives}")
    for script in configs[0].parent.glob("*.cmake"):
        for old in (ROOT, source, built or build, first):
            require(str(old) not in script.read_text(), f"{script.name} names {old}")
    print(f"install: moved to a path with spaces; its {'' if built else 'source, build and '}first prefix {'is' if built else 'are'} gone")

    consumer = work / "consumer"
    shutil.copytree(HERE / "consumer", consumer)

    # The control: the same project and options, and the prefix that is no longer there.
    lost = work / "lost build"
    said = configure("lost-configure", consumer, lost, f"-DCMAKE_PREFIX_PATH={first}", fails=True)
    require(NOT_FOUND in " ".join(said.split()), f"the lost prefix failed for another reason\n{said}")
    found = cached(lost, "cuda_emulator_DIR")
    require(found == "cuda_emulator_DIR-NOTFOUND", f"the lost prefix gave {found}")
    print("lost prefix: REFUSED, no package found")

    used = work / "consumer build"
    configure("consumer-configure", consumer, used, f"-DCMAKE_PREFIX_PATH={moved}")
    found = cached(used, "cuda_emulator_DIR")
    require(found == str(configs[0].parent), f"the package came from {found}")
    run("consumer-build", "cmake", "--build", used, "--parallel", "1")

    # What the compiler read and what the linker was given, by their own records.
    objects = used / "CMakeFiles" / "consumer.dir"
    include = moved / "include" / "cuda-emulator"
    allowed = (consumer, include, Path("/usr"))
    for unit in UNITS:
        rule = (objects / f"{unit}.o.d").read_text().replace("\\\n", " ")
        read = {(used / name).resolve() for name in shlex.split(rule.split(":", 1)[1])}
        for path in read:
            require(any(root in path.parents for root in allowed), f"{unit} read {path}")
        for header in HEADERS:
            require(include / header in read, f"{unit} did not read the installed {header}")
        ours = sum(include in path.parents for path in read)
        print(f"{unit}: {ours} emulator headers, all from the moved install; {len(read)} files read")
    linked = [a for a in shlex.split((objects / "link.txt").read_text()) if a.endswith((".a", ".so"))]
    require([(used / a).resolve() for a in linked] == archives[-1:], f"the link used {linked}")
    print(f"link: {ARCHIVES[-1]} of the moved install, and no other library file")

    done = subprocess.run([used / "consumer"], input=BEFORE, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    (work / "logs" / "arena.bin").write_bytes(done.stdout)
    require(done.returncode == 0 and not done.stderr, f"the consumer returned {done.returncode}: {done.stderr!r}")
    require(len(done.stdout) == len(AFTER), f"the consumer wrote {len(done.stdout)} bytes")
    wrong = [i for i in range(len(AFTER)) if done.stdout[i] != AFTER[i]]
    require(not wrong, f"{len(wrong)} bytes differ, first at {wrong[:1]}")
    print(f"consumer: MATCH, {len(AFTER)} bytes, {4 * len(GUARD)} of them guards")
    print("relocated_import: 1 moved install used, 1 lost prefix refused")


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--build":
        with tempfile.TemporaryDirectory() as folder:
            main(Path(folder).resolve() / "work", Path(sys.argv[2]).resolve(strict=True), *sys.argv[3:])
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit("usage: python3 check.py NEW_DIRECTORY | --build BUILD [CONFIG]")
