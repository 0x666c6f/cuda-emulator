# SPDX-License-Identifier: Apache-2.0
"""Install the emulator, and build and run a program and its shared library with the installed package alone.

    python3 -IB tests/ballot_library/check.py            the emulator as it is
    python3 -IB tests/ballot_library/check.py --faults   and with one fault in it each, which is safe to run

With --shard cuda_emulator or --shard races it is the half of the programs of that emulator. CTest runs both halves at the same time, on one installed package:

    check.py --package FOLDER cuda_emulator races        install it there, and see that these halves have each program once
    check.py --package FOLDER --shard races              one half, with that package

--launcher ccache takes the compiler cache of the caller's build. The package has the same path each time, so that the cache knows it."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
# The programs for each library, and how many cases they have.
CASES = {"ballots": 19, "operations": 84 + 5 + 14 + 3 + 12, "rows": 5 + 25 + 28, "products": 5 + 68 + 20, "scaled": 50 + 160 + 52 + 8, "exacts": 5 + 6 * 2 * (7 + 2) + 12, "owner": 13}
# owner_* is told whether the program and its library have one p1::emu_rounding or two.
OWNERS = ("1", "2", "2")
NAMES = ("shown", "hidden", "symbolic")
EMULATORS = ("cuda_emulator", "races")
# Every program that runs: without the race check or with it, the kind of library, and the cases.
PROGRAMS = [(checked, emulator, kind, names, part, cases) for checked, emulator in enumerate(EMULATORS)
            for kind, names in enumerate(NAMES) for part, cases in CASES.items()]
GUARD = '  if (!B.cur || B.cur->state != RUN) stop("a warp instruction outside a running lane");\n'
DECLARED = "void ballot_warp(Lane* const l[32]);\n"
INLINE = """inline void ballot_warp(Lane* const l[32]) {
  uint32_t m = 0;
  for (uint32_t i = 0; i < 32; i++) m |= (l[i] && l[i]->in[0] ? 1u : 0u) << i;
  for (uint32_t i = 0; i < 32; i++)
    if (l[i]) l[i]->out[0] = m;
}
"""
DECLARED_ROWS = "void ldmatrix_warp(Lane* const l[32]);\n"
INLINE_ROWS = """inline void ldmatrix_warp(Lane* const l[32]) {
  const uint8_t* row[32];
  for (uint32_t i = 0; i < 32; i++) {
    uint64_t p;
    memcpy(&p, l[i]->in, 8);
    row[i] = (const uint8_t*)(uintptr_t)p;
  }
  for (uint32_t i = 0; i < 32; i++)
    for (uint32_t r = 0; r < 4; r++) memcpy(&l[i]->out[r], row[8 * r + i / 4] + 4 * (i % 4), 4);
}
"""
# The exchanges, the lanes and the scheduler: the library asks the program for them, and has none of its own.
SHARED = ("_ZN3emu11ballot_warpEPKPNS_4LaneE", "_ZN3emu12shuffle_warpILi0EEEvPKPNS_4LaneE", "_ZN3emu12shuffle_warpILi1EEEvPKPNS_4LaneE",
          "_ZN3emu18shuffle_index_warpEPKPNS_4LaneE", "_ZN3emu17shuffle_down_warpEPKPNS_4LaneE", "_ZN3emu9vote_warpILb0EEEvPKPNS_4LaneE",
          "_ZN3emu9vote_warpILb1EEEvPKPNS_4LaneE", "_ZN3emu13ldmatrix_warpEPKPNS_4LaneE",
          *(f"_ZN3emu14vote_part_warpILNS_4VoteE{op}EEEvPKPNS_4LaneE" for op in (0, 1, 3)),
          *(f"_ZN3emu17shuffle_part_warpILNS_3WayE{way}EEEvPKPNS_4LaneE" for way in range(4)),
          "_ZN3emu12mma_k16_warpILi5ELi10EEEvPKPNS_4LaneE", "_ZN3emu12mma_k16_warpILi8ELi7EEEvPKPNS_4LaneE",
          *(f"_ZN3emu8mma_gb109e4m3_warpILj{i // 32}ELj{i // 16 % 2}ELj{i // 4 % 4}ELj{i % 4}EEEvPKPNS_4LaneE" for i in range(128)),
          *(f"_ZN2p113mxf4_exchangeILj{i // 16 * 2}ELj{i // 8 % 2}ELj{i // 4 % 2 * 2}ELj{i % 4}EEEvPKPN3emu4LaneE" for i in range(32)),
          *(f"_ZN3emu10int_detail4warpILj{bits}ELb{signed}EEEvPKPNS_4LaneE" for bits, signed in ((8, 1), (8, 0), (4, 0))),
          *(f"_ZN3emu9mma_exact6detail4warpILNS1_2OpE{op}EEEvPKPNS_4LaneE" for op in range(3)), "_ZN3emu1BE", "_ZN3emu5yieldENS_5StateE")


def local(exchange):
    """The call with a function of the header, as an inline exchange was."""
    return f"warp_op({exchange}, ", f"warp_op([](Lane* const* l) {{ {exchange}(l); }}, "


# Name: what changes in the files, and how many cases of each program are wrong then with each kind of library: none for a program that is not named. Two rows
# where the race check makes a difference: without it and with it.
FAULTS = {
    "a ballot in each library": ((("cuda_emu.h", DECLARED, INLINE), ("cuda_emu.cpp", INLINE.replace("inline ", ""), "")),
                                 {"ballots": (0, 7, 7)}),
    "the other votes and the shuffles in each library": (
        (("cuda_builtins.h", *local("vote_warp<ALL>")), *(("cuda_emu.h", *local(f"shuffle_{x}")) for x in ("warp<KIND>", "index_warp", "down_warp"))),
        {"operations": (0, 20, 20)}),
    "any and all are ballots too": ((("cuda_builtins.h", "return int(warp_op(vote_warp<ALL>, &in, 1).out[0]);",
                                      "return int(warp_op(ballot_warp, &in, 1).out[0] != 0u);"),),
                                    {"ballots": (8, 8, 8), "operations": (17, 17, 17)}),
    "down is an up shuffle": ((("cuda_emu.h", "warp_op(shuffle_down_warp, ", "warp_op(shuffle_warp<1>, "),),
                              {"operations": (9, 9, 9)}),
    "a row load in each library": ((("cuda_emu.h", DECLARED_ROWS, INLINE_ROWS), ("cuda_emu.cpp", INLINE_ROWS.replace("inline ", ""), "")),
                                   {"rows": ((0, 20, 20), (0, 23, 23))}),
    "the race check does not hear of the rows": ((("cuda_emu.cpp", "  if (races_rows && f[0]->fn == ldmatrix_warp) races_rows(f, 32);\n", ""),),
                                                 {"rows": ((0, 0, 0), (15, 15, 15))}),
    "a K = 16 product in each library": ((("cuda_emu.h", "extern template void mma_k16_warp<5, 10>(Lane* const l[32]);\n"
                                           "extern template void mma_k16_warp<8, 7>(Lane* const l[32]);\n", ""),), {"products": (0, 17, 17)}),
    "BF16 is FP16": ((("cuda_emu.h", "warp_op(mma_k16_warp<E, M>, in, 10)", "warp_op(mma_k16_warp<5, 10>, in, 10)"),), {"products": (9, 9, 9)}),
    "a product with another column of B": ((("cuda_emu.h", "b[2 * (t % 4) + e % 2]", "b[2 * (t % 4) + 1 - e % 2]"),), {"products": (5, 5, 5)}),
    "a scaled product in each library": ((("mma_gb10.h", *local("e4m3_warp<BYTE_A, THREAD_A, BYTE_B, THREAD_B>")),
                                          ("mxf4_emu.h", *(text.replace("Lane*", "emu::Lane*") for text in local("mxf4_exchange<BYTE_A, THREAD_A, BYTE_B, THREAD_B>")))),
                                         {"scaled": (0, 34, 34), "owner": (0, 4, 4)}),
    # Of the 5 word runs all stop, and of the 6 loads behind a product all, with the race check and without.
    "an integer or exact product in each library": ((("mma_int.h", *local("warp<BITS, SIGNED_A>")), ("mma_exact.h", *local("warp<op>"))), {"exacts": (0, 17, 17)}),
    "u8 is s8": ((("mma_int.h", "warp_op(warp<BITS, SIGNED_A>, in, 10)", "warp_op(warp<BITS, BITS == 8>, in, 10)"),), {"exacts": (9, 9, 9)}),
    "a call does not bring its rounding": ((("mxf4_emu.h", "in[12] = (uint32_t)emu_rounding;", "in[12] = 0;"),), {"scaled": (25, 25, 25), "owner": (6, 7, 7)}),
    "four selectors of E4M3 are one instruction": ((("mma_gb10.h", "warp_op(e4m3_warp<BYTE_A, THREAD_A, BYTE_B, THREAD_B>,", "warp_op(e4m3_warp<BYTE_A, THREAD_A, BYTE_B, 0>,"),),
                                                  {"scaled": (121, 121, 121)}),
    "words of another row": ((("cuda_emu.cpp", "row[8 * r + i / 4]", "row[8 * r + i % 4]"),), {"rows": ((30, 30, 30), (15, 15, 15))}),
}


CORE = "-DCMAKE_CXX_FLAGS=-DCUDA_EMU_CORE_TYPES_ONLY"  # as the emulator's own build: its files read the runtime API only where they need it
LAUNCHER = []  # with --launcher: the compiler cache of the caller's build


def run(*command, ok=(0,)):
    # Nothing of the caller's build, but its folder for temporary files and the compiler cache that it names.
    env = {"PATH": os.environ["PATH"], "TMPDIR": tempfile.gettempdir(), "LC_ALL": "C"}
    if LAUNCHER:
        env.update({k: v for k, v in os.environ.items() if k == "HOME" or k.startswith("CCACHE_")})
    r = subprocess.run([str(c) for c in command], env=env, capture_output=True, text=True, timeout=600)
    if r.returncode not in ok:
        raise SystemExit(f"{command}: {r.returncode}\n{r.stdout}{r.stderr}")
    return r


def symbols(*command):
    return {line.split()[-1]: line.split()[-2] for line in run("nm", *command).stdout.splitlines() if len(line.split()) > 1}


def has_the_check(root):
    """Some calls here are made where no lane runs. Without the emulator's check they have no defined end, so its text is read before anything is built."""
    r = run(sys.executable, "-IB", ROOT / "tests/vote_lane/source.py", root, ok=(0, 1))
    return r.returncode == 0, r.stdout.strip()


def shard(emulator):
    return [program for program in PROGRAMS if emulator in (None, program[1])]


def sources():
    """What the package is made of, so that no half runs with the package of other sources."""
    files = [f for part in LIBRARY for f in ([ROOT / part] if (ROOT / part).is_file() else sorted((ROOT / part).rglob("*"))) if f.is_file()]
    return hashlib.sha256("".join(f"{f.relative_to(ROOT)} {hashlib.sha256(f.read_bytes()).hexdigest()}\n" for f in files).encode()).hexdigest()


def install(work, name, changes, fast):
    source, prefix = work / "source", work / "prefix"
    source.mkdir()
    for part in LIBRARY:
        (shutil.copytree if (ROOT / part).is_dir() else shutil.copy)(ROOT / part, source / part)
    for file, old, new in changes:
        text = (source / "emu" / file).read_text()
        if text.count(old) != 1:
            raise SystemExit(f"{file} has not one place for the fault: {old}")
        (source / "emu" / file).write_text(text.replace(old, new))
    safe, text = has_the_check(source)
    if not safe:
        raise SystemExit(f"{name}: not built\n{text}")
    run("cmake", "-S", source, "-B", work / "library", "-DBUILD_TESTING=OFF", "-DCMAKE_BUILD_TYPE=Release", CORE, *LAUNCHER, *fast, f"-DCMAKE_INSTALL_PREFIX={prefix}")
    run("cmake", "--build", work / "library", "--parallel", "3")
    run("cmake", "--install", work / "library")
    shutil.rmtree(source)
    return prefix


def check(work, name, changes, wrong, emulator=None, prefix=None):
    work.mkdir()
    fast = ["-DCMAKE_CXX_FLAGS_RELEASE=-O1"] if changes else []  # a copy with a fault is compiled faster
    prefix = prefix or install(work, name, changes, fast)
    programs, build = shard(emulator), work / "consumer"
    run("cmake", "-S", HERE / "consumer", "-B", build, "-DCMAKE_BUILD_TYPE=Release", *LAUNCHER, *fast, f"-DCMAKE_PREFIX_PATH={prefix}")
    targets = ["--target", *(f"{part}_{of}_{names}" for _, of, _, names, part, _ in programs)] if emulator else []
    run("cmake", "--build", build, "--parallel", "3", *targets)

    def judge(checked, emulator, kind, names, part, cases):
        counts = wrong.get(part, (0, 0, 0))
        program, count = build / f"{part}_{emulator}_{names}", (counts[checked] if len(counts) == 2 else counts)[kind]
        if not changes:
            needs, has = symbols("-D", build / f"libvotes_{emulator}_{names}.so"), symbols("-D", "--defined-only", program)
            for symbol in SHARED:
                if needs.get(symbol) != "U" or symbol not in has:
                    raise SystemExit(f"{program.name}: {symbol} is {needs.get(symbol)} in the library and {has.get(symbol)} in the program")
        r = run(program, *([OWNERS[kind]] if part == "owner" else []), ok=(int(count != 0),))
        if r.stdout != f"{cases} cases, {count} not as declared\n" or (not count and r.stderr):
            raise SystemExit(f"{name}, {program.name}: want {count} wrong\n{r.stdout}{r.stderr}")
        return f"ok {name}, {program.name}: {r.stdout.strip()}"

    with ThreadPoolExecutor(3) as pool:
        return "\n".join(pool.map(lambda program: judge(*program), programs))


def package(folder, shards):
    ran = [program for emulator in shards for program in shard(emulator)]
    if not shards or len(ran) != len(PROGRAMS) or set(ran) != set(PROGRAMS):
        raise SystemExit(f"{shards} do not have each of the {len(PROGRAMS)} programs once")
    if folder.exists():
        if any(folder.iterdir()) and not (folder / "sources").is_file():
            raise SystemExit(f"{folder} is not a folder of this test, and it is not cleared")
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "sources").touch()  # the folder is ours, and has no package yet
    before = sources()
    install(folder, "as it is", (), [])
    shutil.rmtree(folder / "library")
    if sources() != before:
        raise SystemExit("the sources changed during the build")
    (folder / "sources").write_text(before)
    print(f"ok, a package for {len(shards)} shards with {len(ran)} programs and {sum(program[-1] for program in ran)} cases")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    options.add_argument("--faults", action="store_true")
    options.add_argument("--shard", choices=EMULATORS)
    options.add_argument("--package", type=Path)
    options.add_argument("--launcher", help="CMAKE_CXX_COMPILER_LAUNCHER for all that is compiled here")
    options.add_argument("shards", nargs="*")
    options = options.parse_args()
    if options.faults and options.package or options.shards and (options.shard or not options.package):
        raise SystemExit(__doc__)
    if options.launcher:
        LAUNCHER.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={options.launcher}")
    safe, text = has_the_check(ROOT)
    if not safe:
        raise SystemExit(f"nothing is built\n{text}")
    prefix = None
    if options.package:
        folder = options.package.resolve()
        if not options.shard:
            package(folder, options.shards)
            sys.exit()
        prefix, made = folder / "prefix", folder / "sources"
        if not made.is_file() or made.read_text() != sources():
            raise SystemExit(f"{folder} has no package of these sources")
    with tempfile.TemporaryDirectory() as temp:
        if options.faults:  # only the text of an emulator without the check is read
            bare = Path(temp) / "bare"
            shutil.copytree(ROOT / "emu", bare / "emu")
            header = bare / "emu/cuda_emu.h"
            if header.read_text().count(GUARD) != 1:
                raise SystemExit("cuda_emu.h has not one place for the check")
            header.write_text(header.read_text().replace(GUARD, ""))
            if has_the_check(bare)[0]:
                raise SystemExit("an emulator without the check is not refused")
            print("ok, read only: an emulator without the check is refused")
        # Each has a folder of its own, so they run at the same time.
        jobs = {"as it is": ((), {}), **(FAULTS if options.faults else {})}
        with ThreadPoolExecutor(len(jobs)) as pool:
            for said in pool.map(lambda i, job: check(Path(temp) / str(i), job[0], *job[1], options.shard, prefix), range(len(jobs)), jobs.items()):
                print(said, flush=True)
