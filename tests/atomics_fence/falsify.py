# SPDX-License-Identifier: Apache-2.0
"""Build the tests with the emulator, then with copies of it that have one fault each. Every copy must have exactly the number of cases wrong that it is meant to.

    python3 -IB tests/atomics_fence/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-lto".split()
CHECKED = "-fsanitize=thread -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
HEADER, CORE, RACES = "cuda_builtins.h", "cuda_emu.cpp", "shared_races.cpp"
CASES = {"check": 86, "races": 69}
XOR32, XOR64, ADD64 = "CUDA_EMU_ATOMIC_XOR_U32\n", "CUDA_EMU_ATOMIC_XOR_U64\n", "CUDA_EMU_ATOMIC_ADD_U64\n"
XOR, ADD = "__atomic_fetch_xor(word, mask, __ATOMIC_RELAXED)", "__atomic_fetch_add(word, increment, __ATOMIC_RELAXED)"
# The fault, the program that must find it, the file, the last line before the place, the text with its replacement, and how many cases are wrong then.
FAULTS = [
    ("no XOR of 32 bits", "check", HEADER, XOR32, XOR, "*word", 19),
    ("an add for the XOR of 32 bits", "check", HEADER, XOR32, XOR, "__atomic_fetch_add(word, mask, __ATOMIC_RELAXED)", 16),
    ("the XOR of 32 bits returns the new word", "check", HEADER, XOR32, XOR, "__atomic_xor_fetch(word, mask, __ATOMIC_RELAXED)", 4),
    ("an OR for the XOR of 64 bits", "check", HEADER, XOR64, XOR, "__atomic_fetch_or(word, mask, __ATOMIC_RELAXED)", 10),
    ("the XOR of 64 bits loses the upper half", "check", HEADER, XOR64, XOR, "__atomic_fetch_xor(word, mask & 0xFFFFFFFFull, __ATOMIC_RELAXED)", 4),
    ("the add of 64 bits loses the carry", "check", HEADER, ADD64, ADD,
     "[&] { const auto old = *word; *word = (old & ~0xFFFFFFFFull) + (increment & ~0xFFFFFFFFull) | uint32_t(old + increment); return old; }()", 10),
    ("the add of 64 bits returns the new word", "check", HEADER, ADD64, ADD, "__atomic_add_fetch(word, increment, __ATOMIC_RELAXED)", 4),
    ("an atomic in a callback passes", "check", HEADER, "static inline void atomic_word", "!b.cur || b.cur->state != RUN", "!b.cur", 3),
    ("a word of 64 bits at an offset of 4 passes", "check", HEADER, "static inline void atomic_word", "address % sizeof(T)", "address % 4", 2),
    ("null passes", "check", HEADER, "static inline void atomic_word", "!word || ", "", 3),
    ("no limit on the shared memory", "check", HEADER, "static inline void atomic_word", "offset + sizeof(T) > b.sm_size", "false", 3),
    ("only the first weight is read-only", "check", HEADER, "static inline void atomic_word", "address - weights < b.weight_bytes || ", "", 3),
    ("only a start in the weights is refused", "check", HEADER, "static inline void atomic_word", " || weights - address < sizeof(T)", "", 3),
    ("a fence passes anywhere", "check", CORE, "void fence() {", 'if (!B.cur || B.cur->state != RUN) stop("a fence outside a running fiber");', "", 6),
    ("a fence is a barrier", "check", CORE, "void fence() {", "if (races_fence) races_fence();", "block_sync(&launches);", 9),
    ("the race check takes an update for a load", "races", RACES, "#define UPDATE(bits, op)", "emu::ATOMIC_WRITE", "emu::ATOMIC_READ", 24),
    ("the race check sees half of a word of 64 bits", "races", RACES, "#define UPDATE(bits, op)", "bits / 8", "4", 9),
    ("the race check goes on behind a fence", "races", RACES, "void races_fence() {", 'stop("the race check does not follow what a fence orders");', "", 9),
]


def compiled(emu, source, out, *options):
    subprocess.run(["g++", *FLAGS, *options, "-I", emu, "-I", emu / "include", "-c", source, "-o", out], check=True, timeout=300)
    return out


def judged(name, emu, folder, program, wrong, core, races):
    options = CHECKED if program == "races" else []
    objects = [compiled(emu, HERE / f"{program}.cpp", folder / f"{program}.o", *options), core]
    if program == "races":
        objects.append(races)
    exe = folder / program
    subprocess.run(["g++", *objects, "-ldl", "-o", exe], check=True, timeout=300)
    result = subprocess.run([exe], capture_output=True, text=True, timeout=300)
    want = f"{CASES[program]} cases, {wrong} not as declared"
    if (result.returncode, result.stdout.splitlines()[-1:]) != (int(wrong != 0), [want]):
        sys.exit(f"FAIL {name}: want {want}\n{result.stdout}{result.stderr}")
    print(f"ok {name}: {want}", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="atomics-fence-") as temp, ThreadPoolExecutor(4) as pool:
        out = Path(temp)
        good = [pool.submit(compiled, EMU, EMU / source, out / f"{source}.o") for source in (CORE, RACES)]
        core, races = (job.result() for job in good)

        def fault(i, name, program, file, line, old, new, wrong):
            folder = out / str(i)
            shutil.copytree(EMU, folder / "emu")
            path = folder / "emu" / file
            before, mark, behind = path.read_text().partition(line)
            if not mark or old not in behind:
                sys.exit(f"FAIL {file} has no place for the fault: {name}")
            path.write_text(before + mark + behind.replace(old, new, 1))
            own = {file: compiled(folder / "emu", path, folder / f"{file}.o")} if file != HEADER else {}
            judged(name, folder / "emu", folder, program, wrong, own.get(CORE, core), own.get(RACES, races))

        for program in CASES:
            (out / program).mkdir()
        jobs = [pool.submit(judged, "the emulator", EMU, out / program, program, 0, core, races) for program in CASES]
        jobs += [pool.submit(fault, i, *entry) for i, entry in enumerate(FAULTS)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
