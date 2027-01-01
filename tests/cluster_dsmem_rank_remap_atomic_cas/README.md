# atomicCAS on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map word 1 of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank` and call `atomicCAS` on it, once on a 32-bit word (`unsigned int`) and once on a 64-bit word (`unsigned long long`).

- **Rank 0 succeeds:** it passes the peer's exact seed as `compare`, so the peer's word becomes rank 0's value.
- **Rank 1 fails:** its `compare` has one bit flipped (bit 31 of the 32-bit word, bit 40 of the 64-bit one), so the peer's word stays as it was.
- **Returned word:** both calls must return the word they found, whether or not they swapped.

The 64-bit failure differs from the seed only in the high half, so a path that compares only 32 bits would swap and is rejected.

**What it checks, over 2 clusters:**
- 8 returned old values;
- 4 swapped and 4 kept final words;
- 40 words of other slots that stay as they were.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be the exact word of the swapped mapping, and all 8 old values and all 8 final words must miss the intended ones. The direct test runs both modes. `installed.py` replays the GB10 block records with a relocated installed consumer.

GB10: CUDA 13.5 for sm_121a emits `atom.relaxed.gpu.shared::cluster.cas.b32` and `.cas.b64` for these calls. The records of both modes are in `gb10-2265.txt` (gate 2265 on Spark A).
