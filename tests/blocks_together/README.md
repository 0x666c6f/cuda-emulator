# Blocks side by side

CPU test of `emu::blocks_together`: blocks of a launch that are there at once, take turns and wait for each other. It is synthetic. The turns are drawn and are no claim about a device's order or time.

Every case is a process of its own for at most 20 seconds. Its output and how it ends are compared.

## `check.cpp`: 138 cases

The first 108 are nine launches, each in four block orders with three seeds:

| Launch | What is right at the end |
|---|---|
| 13 blocks, with 2, 5, 13 and 40 at once | each block finds its own words in dynamic shared memory and in a `__shared__` variable behind six barriers, and its own `__syncthreads_or` |
| a ring of 2, 3 and 9 blocks for six laps, which waits both ways: for the word of the block before, and until the block behind has taken the last one | every word of the chain, worked out in one loop |
| a queue with 74 items in four places, with 2 and 6 blocks at once: one block fills a place, another empties it, and both wait | 1,184 words |

The waits are as a kernel has them: one thread reads the count as `volatile`, two block barriers, a loop, and fences around the count.

| Other cases | What |
|---|---|
| turns | the same for the same seed, others for another seed and in the next launch, and also between warp instructions |
| the default | the lanes and the random state of a launch of the emulator from before this option, as literal numbers. Also behind a launch with blocks side by side |
| host threads | two at once with blocks side by side each; what `ready()` sets for the kernel; the weights and the launch count |
| waits that cannot end | a cycle of two, a cycle of three beside blocks that end, a block that has not started, one block alone: each stops at the limit. With a place for the block, or in another block order, it ends |
| the limit | counts from the last block that ended |
| refusals | one region for two blocks, also if only the 4,096 bytes behind it overlap; no region; a small one; no `ready()`; no turns; 257 blocks; the setting and a launch from inside a kernel or `ready()`; an empty grid; a stop and a write past the shared memory name their block |

`races.cpp` has the race check, with 2, 5 and 16 blocks at once and three seeds each, 130 cases:

- **A ring:** the turn goes round all blocks twice, and each reads what the one before it wrote. It passes with both fences and is a race without either, with a block fence for either, and if only the first lap has them.
- **A chain** of more blocks than there are at once.
- **What the blocks do between each other:** a block fence still counts when other blocks have updated the word since, a write behind two reads is a race if one of them is another block's, and a copy of what another block wrote needs the fence before it starts.
- **Launches before and behind**, one block after the other or not, take nothing over.

`races 48` runs the kernels with 48 blocks. CTest starts both behind [`launch_inside/source.py`](../launch_inside/source.py), as they launch from inside a kernel.

`python3 -IB tests/blocks_together/falsify.py` builds the emulator as it is and eight copies with one fault each. Each copy must have its own number of wrong cases. CTest does not run it.

`python3 -IB tests/blocks_together/falsify_races.py` does the same for the race check, with four copies.
