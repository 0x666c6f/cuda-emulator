# SPDX-License-Identifier: Apache-2.0
"""Install the emulator, and build and run a program and its shared library with the installed package alone.

    python3 -IB tests/ballot_library/check.py            the emulator as it is
    python3 -IB tests/ballot_library/check.py --faults   and with one fault in it each, which is safe to run"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARY = ("CMakeLists.txt", "cmake", "emu", "LICENSE", "NOTICE", "LICENSES")
# Two programs for each library, and how many cases they have.
CASES = {"ballots": 19, "operations": 84 + 5 + 14 + 3 + 12}
NAMES = ("shown", "hidden", "symbolic")
GUARD = '  if (!B.cur || B.cur->state != RUN) stop("a warp instruction outside a running lane");\n'
DECLARED = "void ballot_warp(Lane* const l[32]);\n"
INLINE = """inline void ballot_warp(Lane* const l[32]) {
  uint32_t m = 0;
  for (uint32_t i = 0; i < 32; i++) m |= (l[i]->in[0] ? 1u : 0u) << i;
  for (uint32_t i = 0; i < 32; i++) l[i]->out[0] = m;
}
"""
# The exchanges, the lanes and the scheduler: the library asks the program for them, and has none of its own.
SHARED = ("_ZN3emu11ballot_warpEPKPNS_4LaneE", "_ZN3emu12shuffle_warpILi0EEEvPKPNS_4LaneE", "_ZN3emu12shuffle_warpILi1EEEvPKPNS_4LaneE",
          "_ZN3emu18shuffle_index_warpEPKPNS_4LaneE", "_ZN3emu17shuffle_down_warpEPKPNS_4LaneE", "_ZN3emu9vote_warpILb0EEEvPKPNS_4LaneE",
          "_ZN3emu9vote_warpILb1EEEvPKPNS_4LaneE", "_ZN3emu1BE", "_ZN3emu5yieldENS_5StateE")


def local(exchange):
    """The call with a function of the header, as an inline exchange was."""
    return f"warp_op({exchange}, ", f"warp_op([](Lane* const* l) {{ {exchange}(l); }}, "


# Name: what changes in the files, and how many cases of each program are wrong then with each kind of library.
FAULTS = {
    "a ballot in each library": ((("cuda_emu.h", DECLARED, INLINE), ("cuda_emu.cpp", INLINE.replace("inline ", ""), "")),
                                 {"ballots": (0, 7, 7), "operations": (0, 0, 0)}),
    "the other votes and the shuffles in each library": (
        (("cuda_builtins.h", *local("vote_warp<ALL>")), *(("cuda_emu.h", *local(f"shuffle_{x}")) for x in ("warp<KIND>", "index_warp", "down_warp"))),
        {"ballots": (0, 0, 0), "operations": (0, 20, 20)}),
    "any and all are ballots too": ((("cuda_builtins.h", "return int(warp_op(vote_warp<ALL>, &in, 1).out[0]);",
                                      "return int(warp_op(ballot_warp, &in, 1).out[0] != 0u);"),),
                                    {"ballots": (8, 8, 8), "operations": (17, 17, 17)}),
    "down is an up shuffle": ((("cuda_emu.h", "warp_op(shuffle_down_warp, ", "warp_op(shuffle_warp<1>, "),),
                              {"ballots": (0, 0, 0), "operations": (10, 10, 10)}),
}

def run(*command, ok=(0,)):
    # Nothing of the caller's build, but its folder for temporary files.
    env = {"PATH": os.environ["PATH"], "TMPDIR": tempfile.gettempdir(), "LC_ALL": "C"}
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


def check(work, name, changes, wrong):
    work.mkdir()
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
    run("cmake", "-S", source, "-B", work / "library", "-DBUILD_TESTING=OFF", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={prefix}")
    run("cmake", "--build", work / "library", "--parallel", "3")
    run("cmake", "--install", work / "library")
    shutil.rmtree(source)
    build = work / "consumer"
    run("cmake", "-S", HERE / "consumer", "-B", build, "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={prefix}")
    run("cmake", "--build", build, "--parallel", "3")
    said = []
    for emulator in ("cuda_emulator", "races"):
        for kind, names in enumerate(NAMES):
            for part, cases in CASES.items():
                program, count = build / f"{part}_{emulator}_{names}", wrong[part][kind]
                if not changes:
                    needs, has = symbols("-D", build / f"libvotes_{emulator}_{names}.so"), symbols("-D", "--defined-only", program)
                    for symbol in SHARED:
                        if needs.get(symbol) != "U" or symbol not in has:
                            raise SystemExit(f"{program.name}: {symbol} is {needs.get(symbol)} in the library and {has.get(symbol)} in the program")
                r = run(program, ok=(int(count != 0),))
                if r.stdout != f"{cases} cases, {count} not as declared\n" or (not count and r.stderr):
                    raise SystemExit(f"{name}, {program.name}: want {count} wrong\n{r.stdout}{r.stderr}")
                said.append(f"ok {name}, {program.name}: {r.stdout.strip()}")
    return "\n".join(said)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--faults"]):
        raise SystemExit(__doc__)
    safe, text = has_the_check(ROOT)
    if not safe:
        raise SystemExit(f"nothing is built\n{text}")
    with tempfile.TemporaryDirectory() as temp:
        if sys.argv[1:]:  # only the text of an emulator without the check is read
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
        jobs = {"as it is": ((), dict.fromkeys(CASES, (0, 0, 0))), **(FAULTS if sys.argv[1:] else {})}
        with ThreadPoolExecutor(len(jobs)) as pool:
            for said in pool.map(lambda i, job: check(Path(temp) / str(i), job[0], *job[1]), range(len(jobs)), jobs.items()):
                print(said, flush=True)
