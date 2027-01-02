# atomicSub and int atomicAdd on a cluster peer's shared memory, at the wrap points

In each 4-block cluster, ranks 0 and 1 map words 0 to 3 of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank`. Word 4 is a guard.

| Word | Call | Seed (receiver b) | Operand (caller c) | Result |
|---|---|---|---|---|
| 0 | `atomicSub(unsigned*)` | b | 9 + c | wraps below 0 to the top |
| 1 | `atomicSub(int*)` | INT_MIN + b | 3 + c | wraps to near INT_MAX |
| 2 | `atomicAdd(int*)` | INT_MAX - b | 5 + c | wraps to near INT_MIN |
| 3 | `atomicSub(int*)` | -5 - b | -7 - c | subtracting a negative number adds |

**What it checks:**
- 16 returned old values;
- 16 final words;
- 24 unchanged words.

**Wrong-peer control:** it swaps the two target ranks, and all 16 old values and all 16 final words must move. A subtraction that saturates instead of wrapping is rejected.

**One source for both sides:** `check.cpp` builds for both. nvcc builds it unchanged for sm_121a, where every call is an `atom.relaxed.gpu.shared::cluster.add.u32`, and `atomicSub` adds the negated operand. GB10 gate 2306 gave the 16 block records in `gb10-2306.txt`.
