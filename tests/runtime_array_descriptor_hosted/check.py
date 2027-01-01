"""Compiles the layout assertions of tests/installed_runtime_array_descriptor_layout against the installed emulator, on a machine without CUDA.

    python3 -IB check.py CXX CMAKE BUILD CONFIG

The assertions hold the numbers of CUDA 13.5. The faults show that a wrong place, type or number does not compile."""
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONSUMER = ROOT / "tests/installed_runtime_array_descriptor_layout/consumer"
SWAPPED = {"pitch 2D width offset", "pitch 2D height offset"}
# name: (the text in texture_types.h, what is there instead, the assertions that have to fail)
FAULTS = {
    "flags 4 bytes later, the size as before": ("  unsigned int flags;\n};\nenum cudaResourceViewFormat", "  unsigned int before, flags;\n};\nenum cudaResourceViewFormat", {"resource flags offset"}),
    "width and height swapped": ("size_t width, height, pitchInBytes;", "size_t height, width, pitchInBytes;", SWAPPED),
    "narrow width, height and pitch": ("size_t width, height, pitchInBytes;", "unsigned int width, height, pitchInBytes;",
                                       {f"pitch 2D {member} {what}" for member in ("width", "height", "pitch") for what in ("offset", "type")}),
    "first and last layer of a view swapped": ("firstLayer, lastLayer;", "lastLayer, firstLayer;", {"CUDA resource view first layer offset", "CUDA resource view last layer offset"}),
}


def run(*command):
    done = subprocess.run([str(part) for part in command], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "LC_ALL": "C"})
    return done.returncode, done.stdout


def must(*command):
    code, words = run(*command)
    assert code == 0, f"{command}: exit {code}\n{words}"
    return words


def once(text, old, new):
    assert text.count(old) == 1, f"{old!r} is there {text.count(old)} times"
    return text.replace(old, new)


def main(cxx, cmake, build, config):
    supported = (CONSUMER / "abi.cpp").read_text()
    view = [line for line in (CONSUMER / "reference_gaps.cpp").read_text().splitlines() if line.startswith("static_assert(") and "CUDA resource view " in line]
    assert (supported.count("\nstatic_assert("), len(view)) == (64, 16), "the consumer has other assertions"
    with tempfile.TemporaryDirectory(prefix="array descriptor ") as d:
        work = Path(d)
        must(cmake, "--install", build, "--prefix", work / "first", *(["--config", config] if config else []))
        package = work / "moved" / "package"
        package.parent.mkdir()
        (work / "first").rename(package)
        header, = package.rglob("texture_types.h")

        # The consumer's own project. Its dependency file names the headers that the compiler read.
        must(cmake, "-S", CONSUMER, "-B", work / "consumer", "-G", "Unix Makefiles", f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_PREFIX_PATH={package}")
        must(cmake, "--build", work / "consumer")
        read = (work / "consumer/CMakeFiles/normal.dir/abi.cpp.o.d").read_text().replace("\\\n", " ").replace("\\ ", " ")
        assert str(header) in read and str(ROOT / "emu") not in read, f"not the moved package:\n{read}"
        print("moved package: 64 of 64 assertions hold")

        includes = [header.parent, *(p for p in [header.parent.parent] if (p / "cuda_emu.h").is_file())]
        text = header.read_text()

        def compiled(number, types, source):
            """The assertions that fail, all others hold."""
            folder = work / f"case{number}"
            folder.mkdir()
            (folder / "texture_types.h").write_text(types)
            (folder / "all.cpp").write_text(source + "\n".join(view) + "\n")
            code, words = run(cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-fmax-errors=0", "-fsyntax-only", f"-I{folder}", *(f"-I{p}" for p in includes), folder / "all.cpp")
            errors = re.findall(r"error: (.*)", words)
            failed = {e.removeprefix("static assertion failed: ") for e in errors if e.startswith("static assertion failed: ")}
            assert len(failed) == len(errors) and (code != 0) == bool(errors), words
            return failed

        got = compiled("", text, supported)
        assert not got, f"the installed header differs from CUDA 13.5: {sorted(got)}"
        print("as it is: all 80 hold")
        cases = {name: (once(text, old, new), supported, due) for name, (old, new, due) in FAULTS.items()}
        cases["another place in the consumer"] = (text, once(supported, "offsetof(cudaResourceDesc, flags) == 136", "offsetof(cudaResourceDesc, flags) == 140"), {"resource flags offset"})
        with ThreadPoolExecutor(2) as pool:
            failed = list(pool.map(lambda item: compiled(item[0], *item[1][:2]), enumerate(cases.values())))
        for (name, (_, _, due)), got in zip(cases.items(), failed):
            print(f"{name}: {', '.join(sorted(got)) or 'nothing'} refused")
        for (name, (_, _, due)), got in zip(cases.items(), failed):
            assert got == due, f"{name}: refused {sorted(got)}, due {sorted(due)}"
    print("runtime_array_descriptor: PASS")


if __name__ == "__main__":
    main(*sys.argv[1:])
