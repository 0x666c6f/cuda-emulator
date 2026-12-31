# atomicExch on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map word 1 of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank` and call `atomicExch` on three words: `unsigned int`, `float` and `unsigned long long`.

- **Returned words:** each call must return the peer's seed.
- **Final words:** each peer word must end up as the caller's value.
- **Float words:** the seeds are quiet NaNs with payloads, of both signs, and a negative zero in another slot. The exchanged values are signalling NaNs with payloads. An exchange passes them on bit for bit, so a path that goes through float arithmetic and quiets a NaN is rejected.
- **64-bit words:** the values differ from the seeds in both halves, so a path that writes only 32 bits is rejected.

**What it checks, over 2 clusters:**
- 12 returned old values;
- 12 exchanged final words;
- 60 words of other slots that stay as they were.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be the exact word of the swapped mapping, and all 12 old values and all 12 final words must miss the intended ones.

GB10: CUDA 13.5 for sm_121a emits `atom.relaxed.gpu.shared::cluster.exch.b32` (twice) and `.exch.b64`. The 16 block records of both modes are in `gb10-2267.txt` (gate 2267 on Spark A). `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
