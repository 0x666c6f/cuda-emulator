# atomicInc and atomicDec on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map words of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank` and call `atomicInc` and `atomicDec` on them. Each derives its limits from the peer's seeds.

CUDA defines the results as follows:
- `atomicInc(p, limit)` stores `old >= limit ? 0 : old + 1`.
- `atomicDec(p, limit)` stores `(old == 0 || old > limit) ? limit : old - 1`.

Each call covers one case:

| Word | Operation | Rank 0 | Rank 1 |
|---|---|---|---|
| 0 | `atomicInc` | old equals the limit: wraps to 0 | adds 1 |
| 1 | `atomicInc` | old above the limit: wraps to 0 | reaches the limit |
| 3 | `atomicDec` | old above the limit: becomes the limit | subtracts 1 |
| 4 | `atomicDec` | old is 0, limit 0x7777 + its block: becomes the limit | old is 0, limit 0xFFFFFFFF: becomes the limit |

Words 2 and 5 are guards.

**What it checks, over 2 clusters:**
- 16 returned old values;
- 16 final words, 10 of which wrapped;
- 32 unchanged words.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be the exact word of the swapped mapping. It must miss 12 old values: word 4 is 0 in every block, so its 4 returned values are the same under both mappings. It must also miss all 16 final words.

GB10: CUDA 13.5 for sm_121a emits `atom.relaxed.gpu.shared::cluster.inc.u32` and `.dec.u32`. The 16 block records of both modes are in `gb10-2270.txt` (gate 2270 on Spark A). `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
