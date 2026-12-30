# CUDA Tile C++

[docs/TILE_CXX.md](../../docs/TILE_CXX.md) has the rules. [tiles.cu](tiles.cu) is one source for `nvcc --enable-tile` and for the emulator.

| Part of `check.py` | What it holds | Bytes |
|---|---|---|
| `real` | FP32, FP64, FP16 and BF16: each operator, four roundings, flushing to zero, `fma`, `max`, `min`, comparisons. 4,096 pairs each, with special numbers against each other, and quotients and products on both sides of the smallest normal number | 2,588,672 |
| `whole` | Eight types of whole numbers with each operator | 2,732,032 |
| `casts` | All 168 pairs of two types, and the roundings | 2,580,480 |
| `shapes` | Shapes, broadcasting, reductions, views over the edges of a tensor in three layouts, tiles of pointers, each padding, `bid` | 28,416 |
| `types` | [types.cu](types.cu): 335 lines on which types and shapes go together, and what comes out, against CUDA's own header | |
| `stops` | 10 cases that must stop, with their words | |
| `faults` | 6 changes of the source, one at a time. Each shows in its groups | |
| `refused` | 8 uses that must not compile | |

The first four run in three orders of the blocks. One GB10 (CUDA 13.5, `tileiras` for `sm_121`) gave the 608 digests of [gb10.txt](gb10.txt) on 29 December 2026, twice the same. With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -std=c++20 --enable-tile -arch=sm_121 tiles.cu -o tiles
mkdir out && for part in real whole casts shapes; do ./tiles $part out/$part; done
python3 -IB check.py digests out     # the lines of gb10.txt
nvcc -std=c++20 --enable-tile -arch=sm_121 types.cu -o types && ./types     # types.txt
```

Not compared: pairs of two different FP64 NaNs, and whole numbers divided by 0 or −1.
