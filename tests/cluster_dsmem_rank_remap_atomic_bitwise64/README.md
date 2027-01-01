# atomicAnd, atomicOr and atomicXor on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map words of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank`. They apply three operations, on `unsigned int`, `unsigned long long` and `long long` words:
- `atomicAnd` to word 0;
- `atomicOr` to word 1;
- `atomicXor` to word 3.

Word 2 is a guard.

- **AND and OR:** each caller clears or sets one bit in the low half and one in the high half. The seeds have the AND bits set and the OR bits clear, so every call changes the word.
- **XOR:** the XOR operands differ by caller in both halves.
- **Low-half-only path:** a path that applies a 64-bit operation to the low 32 bits only would leave a high half unchanged. It is rejected.

**What it checks, over 2 clusters:**
- 36 returned old values;
- 36 final words;
- 60 unchanged words.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be the exact word of the swapped mapping, and all 36 old values and all 36 final words must miss the intended ones.

GB10: CUDA 13.5 for sm_121a emits `atom.relaxed.gpu.shared::cluster.{and,or,xor}.b32` and `.b64`. The 16 block records of both modes are in `gb10-2282.txt` (gate 2282 on Spark A). `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
