# float and double atomicAdd on a cluster peer's shared memory

In each 4-block cluster, ranks 0 and 1 map words 0 to 6 of the shared memory of ranks 2 and 3 with `__cluster_map_shared_rank` and call `atomicAdd(float*)` and `atomicAdd(double*)` on them. Word 7 is a guard.

A GB10 adds in shared memory, including that of another block of the cluster, differently from global memory. The cases:

| Word | Seed (receiver) | Operand (caller) | What a GB10 gives |
|---|---|---|---|
| 0 | subnormal | subnormal | the exact subnormal sum, not flushed |
| 1 | 1 + 2b ulp | half an ulp | the tie, rounded to even |
| 2 | -0 | +0 | +0 |
| 3 | signalling NaN with a payload | 1 | FP32: 0x7FFFFFFF; FP64: the seed, made quiet |
| 4 | 1 + b ulp | NaN with a payload | FP32: 0x7FFFFFFF; FP64: the operand, made quiet |
| 5 | +inf | -inf | FP32: 0x7FFFFFFF; FP64: 0xFFF8000000000000 |
| 6 | FP32: the largest subnormals; FP64: a signalling NaN | FP32: subnormal; FP64: a quiet NaN | FP32: a sum that crosses into the normal range; FP64: the seed, made quiet |

**What it checks:**
- 56 returned old values;
- 56 sums;
- 72 unchanged words.

**Wrong-peer control:** it swaps the two target ranks. Every result must then be that of the swapped mapping. 40 old values and 16 sums move; the rest agree under both mappings, such as equal seeds and NaN results.

**One source for both sides:** `check.cpp` builds for both. nvcc builds it unchanged for sm_121a, where it emits `atom.relaxed.gpu.shared::cluster.add.f32` and `.add.f64`. The host compiler builds it for the emulator.

GB10: gate 2303 on Spark A gave the 16 block records in `gb10-2303.txt`. `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
