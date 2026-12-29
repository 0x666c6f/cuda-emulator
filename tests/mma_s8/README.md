# Signed byte matrix multiply

Include `mma_s8.h` explicitly. Call `emu::mma_s8(d, a, b, c)` uniformly in all
32 lanes with four packed A words, two packed B words and four signed C
registers per lane. D may overwrite C. The form
`emu::mma_m16n8k32_s8s8(d, a, b0, b1, lo, hi)` takes C = (lo, lo, hi, hi).
Callers supply valid array lengths and a uniform instruction site. The scheduler
checks participation and instruction identity, not different sites of the same operation.

Only `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` is represented.
See [PTX ISA §9.7.16.5.10 and the integer mma rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16832).
For lane 4g+t, half h and byte i (least significant first), K = 16h+4t+i.
A registers 2h and 2h+1 supply rows g and g+8. B register h supplies column g.
D has columns 2t and 2t+1 in each of those two rows. Add the signed products
and C modulo 2^32. No saturation, alternate signedness or automatic PTX dispatch.
Keep `ptx_traps.h` active for unsupported inline assembly.

Run from the root using Linux and GNU C++17.

```sh
python3 -IB tests/mma_s8/check.py --mutate
python3 -IB tests/mma_s8/check.py --sanitize
python3 -IB tests/mma_s8/check.py --package INSTALL_PREFIX
```

Python packs by matrix coordinates and calculates dense dots with unbounded
integers. Tests isolate every K slot, all 65,536 signed byte pairs, both overflow
directions, independent C words and two warps per block. Mutations must produce
the predicted wrong bits. Refusals require SIGABRT with a specific diagnostic.
With one lane at `__syncwarp()` or at an FP16 MMA, in each of the 32 places, there must also be no output.

This test (`check.py`) does not establish GPU parity. Recorded RTX 4060 Ti (`sm_89`, CUDA 13.5) parity for `emu::mma_s8` (random and `int32` wraparound) is checked separately by `check_sm89.cpp` against `sm89.txt` in CTest (`mma_s8_sm89`).
