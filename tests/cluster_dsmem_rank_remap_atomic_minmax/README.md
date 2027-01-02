# atomicMax and atomicMin on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map words of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank`. They apply `atomicMax` to word 0 and `atomicMin` to word 2, on four types: `unsigned int`, `int`, `unsigned long long` and `long long`. Word 1 is a guard.

- **Rank 0's operands** replace the peer's words.
- **Rank 1's operands** leave them as they were.
- **Every call** must return the peer's seed.

The operands are chosen so that a compare with the wrong signedness decides the other way. So does, for the 64-bit types, a compare of the low 32 bits only: each such operand differs from the seed in the opposite direction in its high and low halves. Either mistake changes a final word.

**What it checks, over 2 clusters:**
- 32 returned old values;
- 16 replaced and 16 kept final words;
- 64 words that stay as they were.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be the exact word of the swapped mapping, and all 32 old values and all 32 final words must miss the intended ones.

GB10: CUDA 13.5 for sm_121a emits `atom.relaxed.gpu.shared::cluster.{max,min}.{u32,s32,u64,s64}`. The 16 block records of both modes are in `gb10-2268.txt` (gate 2268 on Spark A). `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
