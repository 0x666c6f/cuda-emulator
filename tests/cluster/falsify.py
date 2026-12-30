# SPDX-License-Identifier: Apache-2.0
"""Build the cluster tests with the emulator, then with copies of it that have one fault each. The named test must find each fault.

    python3 -IB tests/cluster/falsify.py"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
FLAGS = "-std=c++17 -O1 -w -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off -pthread".split()
CHECKED = ("-DCUDA_EMU_SHARED_RACES -fsanitize=thread --param=tsan-distinguish-volatile=1 -fno-builtin-memcpy -fno-builtin-memmove "
           "-fno-builtin-memset -fno-lto").split()
CORE, RACES, LAUNCH, NAMES = "cuda_emu.cpp", "shared_races.cpp", "launch_ex.h", "cluster.h"
MODE = '        stop("cudaLaunchAttributePortableClusterSizeMode,'
# The fault, the file, its text and the replacement, and the test that finds it. For `launches` also how many launches have another result then.
FAULTS = [
    ("ranks count y first", CORE, "place.block.x + d.x * (place.block.y + d.y * place.block.z)", "place.block.y + d.y * (place.block.x + d.x * place.block.z)", "replay"),
    ("the place in the grid is that of the cluster", CORE, "place.index = {idx.x / d.x,", "place.index = {idx.x % d.x,", "replay"),
    ("a mapped address stays in the block", CORE, "return address(s, rank);\n}\nuint2 cluster_multicast", "return address(s, place.rank);\n}\nuint2 cluster_multicast", "replay"),
    ("a variable is not mapped", CORE, "members.empty() ? own : members[rank].variables", "members.empty() ? own : members[place.rank].variables", "replay"),
    ("every address of the cluster is the block's own", CORE, "own_block_only ? rank == place.rank", "own_block_only ? rank != kNobody", "replay"),
    ("dynamic shared memory starts at 0", CORE, "kDynamic = 0x400", "kDynamic = 0", "replay"),
    ("a wait does not wait", CORE, "if (mine.generation == c.generation) return Met::waits;", "", "replay"),
    ("the barrier waits for threads that have ended", CORE, "  --c.live;\n", "", "replay"),
    ("a thread that ends takes its arrival along twice", CORE, "if (mine.open && mine.generation == c.generation) --c.arrived;", "if (mine.open) --c.arrived;", "replay"),
    ("one arrival counts for the block", CORE, "cluster_begin(c, each * threads);", "cluster_begin(c, threads);", "replay"),
    ("a cluster that does not divide the grid", CORE, 'if (grid.x % per.x || ', 'if (', "check"),
    ("nine blocks are portable", CORE, "non_portable ? kLargestCluster : kPortableCluster", "kLargestCluster", "check"),
    ("a wait without an arrival", CORE, "if (!arrivals[B.cur->tid.x / 32u].open) stop(", "if (false) stop(", "check"),
    ("a write to a block that has ended", CORE, "if (m.region.base[i] != 0xDD) stop(", "if (false) stop(", "check"),
    ("the turns are not asked for between warps", CORE, "(turns->choose || !turns->draw(16))", "(!turns->choose && !turns->draw(16))", "check"),
    ("the mode is taken and changes nothing", LAUNCH, MODE, "        break;\n" + MODE, "launches", 36),
    ("the default mode is taken", LAUNCH, MODE, "        if (!val.portableClusterSizeMode) break;\n" + MODE, "launches", 12),
    ("the default scheduling policy is refused", LAUNCH, "> cudaClusterSchedulingPolicyLoadBalancing)", ">= cudaClusterSchedulingPolicyDefault)", "launches", 12),
    ("a kernel cannot have a larger cluster", CORE, "return all.kernels.count(kernel) != 0;", "return false;", "launches", 12),
    ("every kernel can", CORE, "return all.kernels.count(kernel) != 0;", "return !all.kernels.empty();", "check"),
    ("a kernel keeps the larger cluster", CORE, "  else all.kernels.erase(kernel);\n", "", "check"),
    ("a rank is that of the next block", NAMES, "return emu::cluster_place().rank; }", "return (emu::cluster_place().rank + 1) % emu::cluster_place().size; }", "preferred"),
    ("a preferred cluster of 13 blocks fits", CORE, "<= kLargestCluster) most = preferred;", "<= kPreferredCluster) most = preferred;", "preferred"),
    ("a preferred cluster has to be portable", CORE, "<= kLargestCluster) most = preferred;", "<= kPortableCluster) most = preferred;", "preferred"),
    ("a preferred cluster may have another z", CORE, " || preferred.z != per.z", "", "preferred"),
    ("a preferred cluster does not divide the grid in y", CORE, "if (grid.x % preferred.x || grid.y % preferred.y)", "if (grid.x % preferred.x)", "preferred"),
    ("the parts with regular clusters are not followed", CORE, "if (regular && !preferred(at))", "if (false)", "preferred"),
    ("regular clusters are where the first part has them", CORE, "c.index = {at.x * n.x + i % n.x,", "c.index = {i % n.x,", "preferred"),
    ("a preferred cluster of more than 32 blocks", CORE, "preferred.x * preferred.y * preferred.z > kPreferredCluster)", "false)", "check"),
    ("the barrier orders no memory", RACES, "if (found != S.all->barriers.end()) learn(", "if (false) learn(", "races"),
    ("a relaxed arrival orders memory", CORE, "races_cluster_arrive(w, releasing, lanes & ~releasing,", "races_cluster_arrive(w, lanes, 0,", "races"),
    ("no fence helps a relaxed arrival", RACES, "if (relaxed & (1u << (t % 32u))) sum.take", "if (false) sum.take", "races"),
    ("another block's memory is not looked at", RACES, "const bool remote = owner != &S;", "const bool remote = false;", "races"),
    ("a cluster fence is one of the block", CORE, "fence_of(1u)", "fence_of(0u)", "races"),
    ("a cluster fence is one of all blocks", CORE, "fence_of(1u)", "fence_of(2u)", "races"),
]


def compiled(emu, name, out):
    subprocess.run(["g++", *FLAGS, *(CHECKED if name == "races" else ()), "-I", emu, "-I", emu / "include", "-c", HERE / f"{name}.cpp", "-o", out], check=True, timeout=300)
    return out


def build(work, emu, name, header=False):
    """The test `name` and the emulator in `emu`. With a fault in a header the test is compiled again."""
    objects = [compiled(emu, name, emu / f"{name}.o") if header else work / f"{name}.o"]
    for part in ("api.cpp", CORE) + ((RACES,) if name == "races" else ()):
        objects.append(emu / f"{part}.o")
        if not objects[-1].exists():
            subprocess.run(["g++", *FLAGS, "-I", EMU, "-I", EMU / "include", "-c", emu / part, "-o", objects[-1]], check=True, timeout=300)
    subprocess.run(["g++", *FLAGS, *objects, "-o", emu / name], check=True, timeout=300)
    script = {"replay": "check.py", "launches": "launches.py", "preferred": "preferred.py"}.get(name)
    command = [sys.executable, "-IB", HERE / script, emu / name] if script else [emu / name]
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as late:
        return subprocess.CompletedProcess(command, 1, str(late), "")


def judged(work, i, name, file, old, new, test, lines=None):
    emu = work / str(i)
    shutil.copytree(EMU, emu)
    text = (emu / file).read_text()
    if text.count(old) != 1:
        return f"FAIL {file} has not one place for the fault: {name}"
    (emu / file).write_text(text.replace(old, new))
    result = build(work, emu, test, file.endswith(".h"))
    said = [line for line in result.stdout.splitlines() if line.startswith(("WRONG", "FAIL"))]
    return f"ok {test} finds: {name} ({len(said)} lines)" if result.returncode and said and lines in (None, len(said)) else f"FAIL not found by {test}: {name}\n{result.stdout[-600:]}{result.stderr[-600:]}"


def main():
    with tempfile.TemporaryDirectory(prefix="cluster-faults-") as temp, ThreadPoolExecutor(6) as pool:
        work = Path(temp)
        tests = ("replay", "check", "races", "launches", "preferred")
        list(pool.map(lambda test: compiled(EMU, test, work / f"{test}.o"), tests))
        clean = work / "clean"
        shutil.copytree(EMU, clean)
        for test in tests:
            result = build(work, clean, test)
            if result.returncode:
                sys.exit(f"FAIL the emulator as it is, {test}\n{result.stdout}{result.stderr}")
        failed = 0
        for line in pool.map(lambda job: judged(work, job[0], *job[1]), enumerate(FAULTS)):
            print(line, flush=True)
            failed += line.startswith("FAIL")
        print(f"{len(FAULTS)} faults, {failed} not found")
        sys.exit(failed != 0)


if __name__ == "__main__":
    main()
