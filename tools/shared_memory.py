# SPDX-License-Identifier: Apache-2.0
"""Gives the kernels in object files the shared memory of their launch, with the source as it is.

    g++ ... -include nvcc.h -c launches.cpp                      # it includes the .cu file
    g++ launches.o $(python3 tools/shared_memory.py launches.o) -lcuda_emulator_sim -pthread

A kernel names that memory as `extern __shared__ T s[];`, and nothing defines s. This prints a flag of the linker for each such name, which makes it the memory
that the emulator has for the launch, and one that tells the launch. Then no emu::shared_region() is needed.

It refuses a function that uses two of these names. For CUDA they are one address. g++ takes them for two arrays, keeps old values and says nothing. It leaves the emulator's own names of this kind alone, and those of the C++ library, which std::call_once uses."""
import re
import subprocess
import sys

MEMORY, SWITCH = "cuda_emu_launch_memory", "cuda_emu_names_launch_memory"


def read(flags, file):
    p = subprocess.run(["readelf", *flags, "-W", "--", file], capture_output=True, text=True, errors="replace", env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    if p.returncode or "Error:" in p.stderr:
        sys.exit(f"{file} is no object file: {p.stderr.strip()}")
    return p.stdout.splitlines()


def names(file):
    """The arrays without a definition, and the functions that use two of them."""
    if not any(re.match(r"\s*Type:\s+REL ", line) for line in read(["-h"], file)):
        sys.exit(f"{file} is no object file of g++ -c")
    arrays, functions = set(), []
    for line in read(["-s"], file):
        w = line.split()
        if len(w) != 8 or not w[0].endswith(":") or not w[0][:-1].isdigit():
            continue
        if w[3] == "TLS" and w[6] == "UND" and not w[7].startswith(("_ZN3emu", "_ZSt")) and w[7] != MEMORY:
            arrays.add(w[7])
        if w[3] == "FUNC" and w[6].isdigit():
            functions.append((int(w[6]), int(w[1], 16), int(w[2], 0), w[7]))
    sections = {}
    for line in read(["-S"], file):
        if m := re.match(r"\s*\[\s*(\d+)\]\s+(\S+)", line):
            sections[m[2]] = int(m[1])
    used, section = {}, None
    for line in read(["-r"], file):
        if m := re.match(r"Relocation section '\.rela?(\.[^']*)'", line):
            section = sections.get(m[1])
            continue
        w = line.split()
        if len(w) < 5 or w[4] not in arrays or not re.fullmatch(r"[0-9a-f]+", w[0]):
            continue
        for home, start, size, function in functions:
            if home == section and start <= int(w[0], 16) < start + size:
                used.setdefault(re.sub(r"(\.(cold|part|isra|constprop|lto_priv)(\.\d+)?)+$", "", function), set()).add(w[4])
    return arrays, {f: sorted(a) for f, a in used.items() if len(a) > 1}


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    found = set()
    for file in sys.argv[1:]:
        arrays, twice = names(file)
        for function, both in sorted(twice.items()):
            sys.exit(f"{file}: {function} uses {' and '.join(both)}. They are one memory, and g++ takes them for two: give them one name")
        found |= arrays
    if odd := [n for n in found if not re.fullmatch(r"[\w.$]+", n)]:
        sys.exit(f"names that the linker does not take: {odd}")
    if found:
        print(f"-Wl,--defsym={SWITCH}={MEMORY}_here", *(f"-Wl,--defsym={n}={MEMORY}" for n in sorted(found)))


if __name__ == "__main__":
    main()
