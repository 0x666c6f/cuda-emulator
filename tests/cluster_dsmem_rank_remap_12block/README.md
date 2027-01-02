# Rank-remapped loads and stores in a 12-block cluster

A GB10 runs clusters of up to 16 blocks once a kernel allows non-portable sizes with `cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1)`. Up to now, the fixtures that remap ranks used 8 blocks or fewer. This one runs 2 clusters of 12 blocks:

- **Remote stores:** rank r maps word r of the inbox of rank (5r + 7) mod 12 with `__cluster_map_shared_rank` and stores its tag there. The map is a permutation, so each block receives exactly one tag, in its sender's word.
- **Remote loads:** rank r loads the seed of a guard word of rank (7r + 3) mod 12.
- **Mapping checks:** each block checks its mapped pointers with `__isClusterShared`, `__isCtaShared` and `__cluster_query_shared_rank`, and checks `__clusterSizeInBlocks()`.

**Checks:**
- 24 loads;
- 24 stores;
- 312 words that stay as they were.

**Wrong-peer control:** it maps to (5r + 8) and (7r + 4) mod 12 instead. Every result must then be the exact word of that mapping. All 24 loads must miss the intended ones, and 48 inbox words must differ: in each block, its tag moves to another word.

**Emulator side:** the emulator sets the size permission with `emu::non_portable_clusters`, as `tests/cluster/replay.cpp` does. The GB10 program calls `cudaFuncSetAttribute`.

GB10: CUDA 13.5 for sm_121a emits `mapa`, `ld.shared::cluster.b32` and `st.shared::cluster.b32`. The 48 block records of both modes are in `gb10-2292.txt` (gate 2292 on Spark A). `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
