# SPDX-License-Identifier: Apache-2.0
"""Step whole warps independently inside each logical CUDA block."""
from pathlib import Path
import random
import runpy
import struct

checks = runpy.run_path(str(Path(__file__).with_name("check.py")))
read_capture, verify = checks["read_capture"], checks["verify"]

PARENT_WIDTH = 256
WARP_WIDTH = 32
ROUNDS = 2
UNWRITTEN = 0xffffffff


def warp_program(width, block, warp, shared, output):
    warp_size = width // WARP_WIDTH
    first = warp * WARP_WIDTH
    tile = first // width
    tile_first = tile * width
    generation = 0
    for phase in range(ROUNDS):
        for lane in range(WARP_WIDTH):
            thread = first + lane
            shared[phase][thread] = 0x60000000 | width << 20 | phase << 16 | block << 8 | thread
        yield generation
        generation += 1
        for lane in range(WARP_WIDTH):
            thread = first + lane
            record = ((block * PARENT_WIDTH + thread) * ROUNDS + phase) * warp_size
            for source_warp in range(warp_size):
                output[record + source_warp] = shared[phase][tile_first + source_warp * WARP_WIDTH + lane]
        if phase == 0 and tile % 2:
            yield generation
            generation += 1


def run_block(width, block, output, schedule, conflate=False):
    shared = [[UNWRITTEN] * PARENT_WIDTH for _ in range(ROUNDS)]
    warps = PARENT_WIDTH // WARP_WIDTH
    per_tile = width // WARP_WIDTH
    programs = [warp_program(width, block, warp, shared, output) for warp in range(warps)]
    available = set(range(warps))
    waiting = {}
    finished = set()
    mixed_releases = 0
    sibling_generation_skew = False
    # Prefer the same relative warp of each sibling before the next relative warp.
    interleaved = [tile * per_tile + offset
                   for offset in range(per_tile) for tile in range(warps // per_tile)]
    priority = {warp: index for index, warp in enumerate(interleaved)}
    rng = random.Random(schedule.split(":")[-1])

    while len(finished) != warps:
        if not available:
            raise ValueError(f"{width}-lane block {block}: unfinished warps are waiting at {waiting}")
        if schedule == "ascending":
            warp = min(available)
        elif schedule == "descending":
            warp = max(available)
        elif schedule == "interleaved":
            warp = min(available, key=priority.__getitem__)
        else:
            warp = rng.choice(sorted(available))
        available.remove(warp)
        try:
            generation = next(programs[warp])
        except StopIteration:
            finished.add(warp)
            continue

        tile = warp // per_tile
        if not conflate and any(other != tile and epoch != generation for other, epoch in waiting):
            sibling_generation_skew = True
        key = generation if conflate else (tile, generation)
        arrivals = waiting.setdefault(key, set())
        if warp in arrivals:
            raise ValueError(f"duplicate arrival for warp {warp} at {key}")
        arrivals.add(warp)
        if len(arrivals) == per_tile:
            members = set(range(tile * per_tile, (tile + 1) * per_tile))
            if arrivals != members:
                if not conflate:
                    raise ValueError(f"nonmember release at {key}: {arrivals}")
                mixed_releases += 1
            available.update(waiting.pop(key))

    if waiting:
        raise ValueError(f"unreleased arrivals: {waiting}")
    if schedule == "interleaved" and not conflate and not sibling_generation_skew:
        raise ValueError(f"{width}-lane block {block}: interleaving did not overlap different tile generations")
    return mixed_releases


def replay(schedule, conflate=False):
    words = []
    mixed = {}
    for width in (64, 128):
        output = [UNWRITTEN] * (2 * PARENT_WIDTH * ROUNDS * (width // WARP_WIDTH))
        mixed[width] = sum(run_block(width, block, output, schedule, conflate) for block in range(2))
        words.extend(output)
    return struct.pack(f"<{len(words)}I", *words), mixed


def main():
    capture = read_capture()
    for schedule in ("ascending", "descending", "interleaved", "seeded:17", "seeded:91"):
        data, _ = replay(schedule)
        count = verify(data)
        if data != capture:
            raise ValueError(f"{schedule}: sibling reference differs from job 481")
        print(f"{schedule}: {count:,} reads and all {len(capture):,} GB10 bytes matched")

    damaged, mixed = replay("interleaved", conflate=True)
    if not all(mixed.values()):
        raise ValueError(f"conflated generations did not mix arrivals at both widths: {mixed}")
    verify(damaged, stale=True)
    try:
        verify(damaged)
    except ValueError as exc:
        print(f"conflated generations detected at both widths ({mixed} mixed releases); {exc}")
    else:
        raise ValueError("the conflated generation control passed")


if __name__ == "__main__":
    main()
