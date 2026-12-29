# SPDX-License-Identifier: Apache-2.0
"""The preferred cluster dimension in the emulator, against a GB10 and against the rule of CUDA's header.

    python3 -IB tests/cluster/preferred.py PROBE           compare with preferred.json
    python3 -IB tests/cluster/preferred.py --record OUTPUT  make preferred.json from an output of preferred.cu"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import results  # noqa: E402

GOLDEN = HERE / "preferred.json"
WORDS = 16
REFUSED = 912  # cudaErrorInvalidClusterSize
STOPS = (  # the words with which the emulator stops for what a GB10 refuses with that error
    "a preferred cluster without a cluster dimension", "a preferred cluster without blocks in one dimension", "the dimensions of a preferred cluster are not multiples of those of the cluster",
    "the dimensions of a preferred cluster do not divide those of the grid", "a larger cluster than a GB10 runs")
# At once, as a multiple of 12 blocks, the seed, the order of the preferred clusters and that of the warps.
# Covers all three block orders (ascending, descending, seeded) and all five warp orders (legacy, ascending, descending, seeded, interleaved).
ORDERS = [
    (1, 1, "ascending", "legacy"),
    (2, 2, "descending", "ascending"),
    (3, 3, "seeded:7", "descending"),
    (2, 4, "descending", "seeded:4"),
    (5, 5, "seeded:11", "interleaved:6"),
]


def shapes(name):
    found = []
    for word in re.match(r"grid (\S+), cluster (\S+), preferred ([^\s,]+)", name).groups():
        found.append(None if word in ("none", "0x0x0") else tuple(map(int, word.split("x"))))
    return found


def place(number, dims):
    return number % dims[0], number // dims[0] % dims[1], number // dims[0] // dims[1]


def number(place, dims):
    return place[0] + dims[0] * (place[1] + dims[1] * place[2])


def record(block, grid, cluster):
    """What the header says of a block: all as if the grid had only clusters of its kind."""
    dims = cluster or (1, 1, 1)
    at = place(block, grid)
    inside, index = [a % d for a, d in zip(at, dims)], [a // d for a, d in zip(at, dims)]
    size, blocks = dims[0] * dims[1] * dims[2], 0
    for rank in range(size):
        peer = [i * d + p for i, d, p in zip(index, dims, place(rank, dims))]
        blocks = (blocks * 1664525 + number(peer, grid) + 1) % 2**32
    return [*dims, *inside, *(g // d for g, d in zip(grid, dims)), *index, int(cluster is not None), number(inside, dims), size, blocks]


def forms(name, words):
    """For each part of the grid that a preferred cluster covers: P if it is one, r if it has regular clusters, and X if it is neither."""
    grid, cluster, preferred = shapes(name)
    preferred = preferred or cluster or (1, 1, 1)
    parts = [g // p for g, p in zip(grid, preferred)]
    found = [set() for _ in range(parts[0] * parts[1] * parts[2])]
    for block in range(len(words) // WORDS):
        mine = words[WORDS * block:WORDS * (block + 1)]
        part = number([a // p for a, p in zip(place(block, grid), preferred)], parts)
        found[part].add("P" if shapes(name)[2] and mine == record(block, grid, preferred) else "r" if mine == record(block, grid, cluster) else "X")
    return "".join(form.pop() if len(form) == 1 else "X" for form in found)


def told(data):
    """The one result of an output of the emulator, or all of the GB10."""
    found = {}
    for name, words in results(data).items():
        words = list(struct.unpack(f"<{len(words) // 4}I", words))
        found[name] = (words[:3], words[3:])
    return found


def digest(words):
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).hexdigest()


def ran(name, words):
    grid = shapes(name)[0]
    return len(words) == WORDS * grid[0] * grid[1] * grid[2]


def record_all(path):
    golden = {}
    for name, (status, words) in told(Path(path).read_bytes()).items():
        if status == [REFUSED, REFUSED, 0] and not words:
            golden[name] = {"status": REFUSED}
        elif status == [0, 0, 0] and ran(name, words) and "X" not in forms(name, words):
            golden[name] = {"status": 0, "forms": forms(name, words), "sha256": digest(words)}
        else:
            sys.exit(f"FAIL {name}: {status}, {forms(name, words)}")
    GOLDEN.write_text(json.dumps(golden, indent=0) + "\n")


def emulate(index, name, order, choice):
    """(status, words) of one launch, or what is wrong."""
    times, seed, regions, warps = order
    with tempfile.TemporaryDirectory(prefix="preferred-") as temp:
        out = Path(temp) / "out"
        env = {**os.environ, "CUDA_EMU_BLOCK_ORDER": regions, "CUDA_EMU_WARP_ORDER": warps}
        done = subprocess.run([sys.argv[1], out, str(index), str(times), str(seed), choice], env=env, capture_output=True, text=True, timeout=100)
        if done.stdout != name + "\n":
            return f"the launch is another one: {done.stdout!r}"
        if done.returncode == -6 and done.stderr.startswith(tuple("cuda_emu: " + words for words in STOPS)):
            return REFUSED, []
        if done.returncode or done.stderr:
            return f"returned {done.returncode}: {done.stderr.strip()}"
        status, words = told(out.read_bytes())[name]
        return status[0], words


def judge(name, golden, result):
    """What is wrong with a result that the GB10 has too."""
    if isinstance(result, str):
        return result
    status, words = result
    if status != golden["status"]:
        return f"status {status}, and {golden['status']} on the GB10"
    if status == 0 and not ran(name, words):
        return "another number of words"
    if status == 0 and digest(words) != golden["sha256"]:
        return f"other words. By the rule the parts are {forms(name, words)}, and {golden['forms']} on the GB10"
    return None


def expected_words(name, choice):
    """Expected output words for every block in the grid under the given per-part P/r choice."""
    grid, cluster, preferred = shapes(name)
    part_dims = preferred or cluster or (1, 1, 1)
    parts = [g // p for g, p in zip(grid, part_dims)]
    words = []
    for block in range(grid[0] * grid[1] * grid[2]):
        part = number([a // p for a, p in zip(place(block, grid), part_dims)], parts)
        dims = preferred if choice[part] == "P" else cluster
        words.extend(record(block, grid, dims))
    return words


def check_assignment(name, words, expected_forms):
    """Verify block assignment, rank uniqueness, and cluster membership for every block and cluster."""
    grid, cluster, preferred = shapes(name)
    total = grid[0] * grid[1] * grid[2]
    if len(words) != WORDS * total:
        return f"expected {WORDS * total} words, got {len(words)}"
    part_dims = preferred or cluster or (1, 1, 1)
    parts = [g // p for g, p in zip(grid, part_dims)]
    clusters = {}
    assigned = set()
    for block in range(total):
        rec = words[WORDS * block:WORDS * (block + 1)]
        cdim = tuple(rec[0:3])
        rel = tuple(rec[3:6])
        cgrid = tuple(rec[6:9])
        cidx = tuple(rec[9:12])
        rank, csize, peer_hash = rec[13], rec[14], rec[15]
        at = place(block, grid)
        part = number([a // p for a, p in zip(at, part_dims)], parts)
        want_dims = (preferred if expected_forms[part] == "P" else cluster) or (1, 1, 1)
        if cdim != want_dims:
            return f"block {block}: cluster dim {cdim} != expected {want_dims}"
        if csize != cdim[0] * cdim[1] * cdim[2]:
            return f"block {block}: cluster size {csize} != product of {cdim}"
        if tuple(g // d for g, d in zip(grid, cdim)) != cgrid:
            return f"block {block}: cluster grid {cgrid} != {tuple(g // d for g, d in zip(grid, cdim))}"
        if tuple(a // d for a, d in zip(at, cdim)) != cidx or tuple(a % d for a, d in zip(at, cdim)) != rel:
            return f"block {block}: wrong cluster/relative coordinates {cidx}/{rel}"
        if rank != number(rel, cdim):
            return f"block {block}: bad rank {rank}, expected {number(rel, cdim)}"
        assigned.add(block)
        clusters.setdefault((cdim, cidx), []).append((block, rank, peer_hash))
    if len(assigned) != total:
        return f"assigned {len(assigned)} blocks, expected {total}"
    for (cdim, cidx), members in clusters.items():
        size = cdim[0] * cdim[1] * cdim[2]
        ranks = [r for _, r, _ in members]
        if len(members) != size or len(set(ranks)) != size or set(ranks) != set(range(size)):
            return f"cluster {cidx} ({cdim}): non-unique or incomplete ranks {ranks}"
        if len({h for _, _, h in members}) != 1:
            return f"cluster {cidx} ({cdim}): peers disagree on cluster membership hash"
    return None


def main():
    if sys.argv[1:2] == ["--record"]:
        return record_all(sys.argv[2])
    golden = json.loads(GOLDEN.read_text())
    for name, want in {"grid 12x1x1, cluster 2x1x1, preferred 4x1x1": "PPP", "grid 16x1x1, cluster 2x1x1, preferred 4x1x1": "PPPP", "grid 16x1x1, cluster 2x1x1, preferred 3x1x1": None,
                       "grid 6x1x1, cluster 2x1x1, preferred 4x1x1": None, "grid 8x1x1, cluster none, preferred 4x1x1": None}.items():
        if golden[name] != ({"status": REFUSED} if want is None else {**golden[name], "status": 0, "forms": want}):
            sys.exit(f"FAIL preferred.json is not the capture: {name}")
    jobs = []
    for index, (name, on_gb10) in enumerate(golden.items()):
        parts = on_gb10.get("forms", "")
        mixed = len(set(parts)) == 2
        # Where the GB10 has one kind the emulator has to find it. Which parts have regular clusters because the device is full is told.
        for order in ORDERS:
            jobs.append(("GB10", index, name, order, parts if mixed else "-"))
        # Regular clusters where the GB10 had room for the preferred ones: CUDA permits them for any part.
        if set(parts) == {"P"} and shapes(name)[1] != shapes(name)[2]:
            for choice in ("r" * len(parts), ("Pr" * len(parts))[:len(parts)], ("rP" * len(parts))[:len(parts)]):
                for order in ORDERS:
                    jobs.append(("rule", index, name, order, choice))

    def run(job):
        kind, index, name, order, choice = job
        result = emulate(index, name, order, choice)
        if isinstance(result, str):
            return result, result
        if kind == "GB10":
            wrong = judge(name, golden[name], result)
            if not wrong and result[0] == 0:
                wrong = check_assignment(name, result[1], golden[name]["forms"])
            return result, wrong
        if result[0] != 0 or not ran(name, result[1]):
            return result, f"status {result[0]} or wrong word count"
        if forms(name, result[1]) != choice:
            return result, f"the parts are {forms(name, result[1])}, and not {choice}"
        wrong = check_assignment(name, result[1], choice)
        if not wrong and digest(result[1]) != digest(expected_words(name, choice)):
            wrong = "output bits differ from expected rule words"
        return result, wrong

    failed = 0
    seen_digests = {}
    controls_checked = 0
    with ThreadPoolExecutor(4) as pool:
        for job, (result, wrong) in zip(jobs, pool.map(run, jobs)):
            kind, index, name, order, choice = job
            if wrong:
                failed += 1
                print("FAIL", kind, name, *order, choice[:40], wrong)
                continue
            if result[0] == 0:
                key = (kind, index, choice)
                d = digest(result[1])
                if key in seen_digests and seen_digests[key] != d:
                    failed += 1
                    print("FAIL", kind, name, *order, "output bits differ across schedules")
                seen_digests[key] = d
            # Bad-rank controls: swapped rank and duplicate rank must both be caught on all-preferred and mixed grids.
            if order == ORDERS[0] and result[0] == 0 and (
                (kind == "GB10" and name == "grid 16x1x1, cluster 2x1x1, preferred 4x1x1" and choice == "-")
                or (kind == "GB10" and name == "grid 192x1x1, cluster 2x1x1, preferred 8x1x1, 1024 threads")
                or (kind == "rule" and name == "grid 16x1x1, cluster 2x1x1, preferred 4x1x1" and choice == "PrPr")
            ):
                expect = golden[name]["forms"] if kind == "GB10" else choice
                # Swapped and duplicate ranks in a cluster (blocks 0 and 1; for mixed PrPr also blocks 4 and 5 in the regular cluster).
                pairs = [(0, 1, 0)] + ([(4, 5, 1)] if kind == "rule" and choice == "PrPr" else [])
                for b0, b1, part_idx in pairs:
                    swapped = list(result[1])
                    swapped[WORDS * b0 + 13], swapped[WORDS * b1 + 13] = swapped[WORDS * b1 + 13], swapped[WORDS * b0 + 13]
                    if not check_assignment(name, swapped, expect) or forms(name, swapped)[part_idx] != "X":
                        sys.exit(f"FAIL swapped ranks not caught on {name} ({kind}, blocks {b0},{b1})")
                    if kind == "GB10" and not judge(name, golden[name], (0, swapped)):
                        sys.exit(f"FAIL swapped ranks not caught by digest on {name}")
                    dup = list(result[1])
                    dup[WORDS * b1 + 13] = dup[WORDS * b0 + 13]
                    if not check_assignment(name, dup, expect) or forms(name, dup)[part_idx] != "X":
                        sys.exit(f"FAIL duplicate rank not caught on {name} ({kind}, blocks {b0},{b1})")
                    if kind == "GB10" and not judge(name, golden[name], (0, dup)):
                        sys.exit(f"FAIL duplicate rank not caught by digest on {name}")
                    controls_checked += 2
    if failed:
        sys.exit(1)
    if controls_checked != 8:
        sys.exit(f"FAIL expected 8 bad-rank controls, ran {controls_checked}")
    ok = [g for g in golden.values() if g["status"] == 0]
    parts = "".join(g["forms"] for g in ok)
    rule_configs = len({(index, choice) for kind, index, _, _, choice in jobs if kind == "rule"})
    print(f"{len(ok)} launches equal those of a GB10 across {len(ORDERS)} schedules, with {parts.count('P')} parts of the grid preferred and {parts.count('r')} regular, "
          f"and {len(golden) - len(ok)} are refused as there. {rule_configs} more with regular clusters by the rule across {len(ORDERS)} schedules. "
          f"All {controls_checked} bad-rank controls (swapped and duplicate) are caught")


if __name__ == "__main__":
    main()
