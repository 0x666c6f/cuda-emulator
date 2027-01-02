# SPDX-License-Identifier: Apache-2.0
"""Build check.cpp and races.cpp with copies of the emulator that have one fault each. Every copy must be noticed where it is meant to.

    python3 -IB tests/async_pipeline/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -fno-lto -pthread".split()
CHECKED = "-fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove -fno-builtin-memset -DCUDA_EMU_SHARED_RACES".split()
CORE, RACE, PIPE = "cuda_emu.cpp", "shared_races.cpp", "include/cuda_pipeline.h"
# The fault: the file, its text with the replacement, and what must be wrong: kernels with other bytes ...
VALUES = {
    "a state has another count": (CORE, "const uint64_t state = m.word >>", "const uint64_t state = (m.word ^ kOne) >>", {"states"}),
    "one that drops out is expected again": (CORE, "  if (drop) {\n", "  if (false) {\n", {"stopped"}),
    "tracked copies are no arrival": (CORE, "  *word = m.word -= kOne;\n", "", {"stopped"}),
    "the bytes behind the source stay as they were": (CORE, "  issue((uint8_t*)dst + from_source, zeros, bytes - from_source);\n", "", {"copies", "copies80", "objects"}),
    "the zeros are one byte short": (CORE, "zeros, bytes - from_source);", "zeros, bytes - from_source - (from_source < bytes));", {"copies", "copies80", "objects"}),
    "an object is copied whole": (PIPE, "copy_unit(to, from, uint32_t(unit)", "copy_unit(to + at, from + at, uint32_t(unit)", {"objects"}),
    "a wait lets one group more go on": (PIPE, "    __pipeline_wait_prior(N);", "    __pipeline_wait_prior(N + 1);", {"stopped"}),
}
# ... or race cases, with how many orders of the warps find it.
RACES = {
    "an arrival publishes nothing": (RACE, "open.clock[i] = std::max(open.clock[i], clock(t)[i]);", ";"),
    "a wait learns nothing": (RACE, "clock(t)[i] = std::max(clock(t)[i], ended.clock[i]);", ";"),
    "a tracked copy publishes nothing": (RACE, "  hear(S.meetings[uintptr_t(word)][0].fences, these);\n", ""),
    "a tracked copy publishes all of its lane": (RACE, "  hear(S.meetings[uintptr_t(word)][0].fences, these);\n", "  races_arrive(word);\n"),
    "each tracking is taken for the first": (RACE, "S.tied = ++S.ties[t];", "S.tied = 1;"),
    "nobody looks for early reads when a copy comes": (RACE, "  if (e.copy) early(e);\n  S.waited", "  S.waited"),
    "a look at a barrier counts as an arrival": (RACE, "how == Touch::arrival ? ATOMIC_WRITE : ATOMIC_READ", "ATOMIC_WRITE"),
    "copies come at once": (CORE, "  tied.push_back({word, B.cur, queue});\n", "  tied.push_back({word, B.cur, queue});\n  land(tied.size() - 1);\n"),
    "a wait brings the copies of the barrier beside it too": (CORE, "if (tied[i].word == word) here", "if (tied[i].word == word || tied[i].word == word - 1) here"),
    "a phase that nobody saw is no matter": (CORE, "    m.unseen = true;\n", ""),
    "a barrier written over is no matter": (CORE, '  if (*word != found->second.word) stop("something else has written over an mbarrier");\n  return', "  return"),
    "a warp at a barrier of the cluster gets no turn while another one looks": (CORE, "if (met == Met::waits) return MEETS;", "if (met == Met::waits) return ENDS;"),
    "wait(batch) waits for the batch": (PIPE, "current_batch > batch ? current_batch - batch : 0", "0"),
}
FOUND = {
    'a wait brings the copies of the barrier beside it too': {'two copiers have ended, read after the wait for the other one': 4, 'two copiers have ended, the source changes after the wait for the other one': 4},
    'a barrier written over is no matter': {'a barrier written over': 1},
    'a look at a barrier counts as an arrival': {'a barrier made invalid while a lane may still wait': 1},
    'a phase that nobody saw is no matter': {'an arrival before the last phase was seen': 1, 'an arrival after a wait that could not see it': 1, 'copies that arrive before the last phase was seen': 1},
    'a tracked copy publishes all of its lane': {'a store before the copy is not tracked with it': 4},
    'a tracked copy publishes nothing': {'the copier itself does not arrive': 4},
    'a wait learns nothing': {'written, arrived, waited, read': 4, 'the same in global memory': 4, 'the same by a token and __mbarrier_test_wait': 4, "written over after the reader's arrival": 4, 'through a third lane and two barriers': 4, 'a lane that left is before the next phase too': 4, 'a buffer used again after all have read it': 4, "an mbarrier behind the cluster's barrier": 15},
    'a warp at a barrier of the cluster gets no turn while another one looks': {"a flag of the other warp behind the cluster's barrier": 13, 'the same flag in the next block': 9, "an mbarrier behind the cluster's barrier": 11},
    'an arrival publishes nothing': {'written, arrived, waited, read': 4, 'the same in global memory': 4, 'the same by a token and __mbarrier_test_wait': 4, "written over after the reader's arrival": 4, 'through a third lane and two barriers': 4, 'a lane that left is before the next phase too': 4, 'a buffer used again after all have read it': 4, "an mbarrier behind the cluster's barrier": 15},
    'copies come at once': {'a barrier made invalid with a copy on its way': 1, 'the copier reads without a wait': 4, 'another lane reads behind a block barrier alone': 4, 'the source changes behind a block barrier alone': 4, 'two copiers have ended, read after the wait for the other one': 4, 'two copiers have ended, the source changes after the wait for the other one': 4},
    'each tracking is taken for the first': {'the first barrier has not those of the second': 4},
    'nobody looks for early reads when a copy comes': {'the copier reads without a wait': 4, 'another lane reads behind a block barrier alone': 4, 'two copiers have ended, read after the wait for the other one': 4},
    'wait(batch) waits for the batch': {'pipe.wait(batch) leaves the batch in flight': 4},
}


def built(folder, file, old, new):
    shutil.copytree(EMU, folder / "emu")
    path = folder / "emu" / file
    text = path.read_text()
    if text.count(old) != 1:
        sys.exit(f"FAIL {file} has not one place for: {old.strip()}")
    path.write_text(text.replace(old, new))
    return ["g++", *FLAGS, "-I", folder / "emu", "-I", folder / "emu/include"], folder / "emu"


def values(work, i, name, file, old, new, wrong):
    build, emu = built(work / f"v{i}", file, old, new)
    subprocess.run([*build, HERE / "check.cpp", emu / "cuda_emu.cpp", emu / "api.cpp", "-o", work / f"v{i}/check"], check=True, timeout=300)
    out = subprocess.run([sys.executable, "-IB", HERE / "check.py", work / f"v{i}/check"], capture_output=True, text=True, timeout=300).stdout
    found = [set(re.findall(r"stopped|\w+(?=, | WRONG)", line.split(": ", 1)[1].split(": ")[0])) if "WRONG" in line or ": stopped: " in line else set() for line in out.splitlines()]
    if any(f != wrong for f in found) or len(found) != 6:
        sys.exit(f"FAIL {name}: want {wrong} in each order\n{out}")
    print(f"ok {name}: {', '.join(sorted(wrong))}", flush=True)


def races(work, i, name, file, old, new):
    build, emu = built(work / f"r{i}", file, old, new)
    subprocess.run([*build, *CHECKED, "-c", HERE / "races.cpp", "-o", work / f"r{i}/races.o"], check=True, timeout=300)
    subprocess.run([*build, work / f"r{i}/races.o", emu / "shared_races.cpp", emu / "cuda_emu.cpp", "-o", work / f"r{i}/races"], check=True, timeout=300)
    out = subprocess.run([work / f"r{i}/races"], capture_output=True, text=True, timeout=300).stdout
    found = {}
    for case in re.findall(r"(?m)^WRONG (.*?)(?:, (?:legacy|ascending|descending|seeded:3|interleaved:4))?(?:, \d blocks)?: want", out):
        found[case] = found.get(case, 0) + 1
    if "--show" in sys.argv: print(f"    {name!r}: {found},")
    elif found != FOUND[name]: sys.exit(f"FAIL {name}: want {FOUND[name]}\n{out}")
    else: print(f"ok {name}: {sum(found.values())} cases wrong", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="pipeline-") as temp, ThreadPoolExecutor(4) as pool:
        work = Path(temp)
        jobs = [pool.submit(races, work, i, name, *entry) for i, (name, entry) in enumerate(RACES.items())]
        jobs += [pool.submit(values, work, i, name, *entry) for i, (name, entry) in enumerate(VALUES.items())]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
