# 64-bit atomicAdd on a cluster peer's shared memory

Two blocks of each 4-block cluster map word 1 of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank` and add a 64-bit increment with `atomicAdd(unsigned long long*, unsigned long long)`. Seeds end in `0xFFFFFF80` and every increment carries out of the low 32 bits, so a path that splits the word into two 32-bit halves, or truncates it, gives a final word with another high half.

The check compares, for 2 clusters: 4 returned old values, 4 carried final words and 20 words of the callers and of the other slots that stay as they were. The wrong-peer control swaps the two peers. Every result must then be the exact word of the swapped mapping, and all 4 old values and all 4 final words must differ from the intended ones. The direct test runs both, and `installed.py` runs both again from a relocated installed package.

GB10: the unchanged kernel, built with CUDA 13.5 for sm_121a, emits a returning `atom.shared::cluster.add.u64` and gives the same 16 block records (64 words and 16 mapping flags) on a GB10 in both modes. They are in `gb10-2263.txt`, and `installed.py` compares the relocated consumer's `--capture` output with them line for line.
