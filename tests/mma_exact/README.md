# Finite m16n8k16 CPU reference

Run `nice -n 15 python3 -IB tests/mma_exact/check.py` from the repository root.
Add `--debug` for -O0 or `--package PREFIX` to test an installed package.
The existing CTest `tensor_fragments` includes a smaller cancellation and chaining check.

Include `mma_exact.h` and call these functions in all 32 lanes of a warp.
No kernel's own wrapper is redirected automatically.

| Function in `emu::mma_exact` | Operands | Input C |
|---|---|---|
| `fp16(c, a, b)` | FP16 | read four FP32 words |
| `mma_bf16(c, a, b0, b1)` | BF16 | zero, ignore destination |
| `mma_bf16_acc(c, a, b0, b1)` | BF16 | read four FP32 words |

A holds four packed pairs, B two, low element first. D overwrites C.
Each call ends in a separate FP32 rounding. No fusion across chained calls.

[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16816-float)
§9.7.16.5.8 defines the fragment layout. The floating-point precision rules
for `mma` leave the reduction order, rounding and subnormal treatment open.
Here finite operands retain subnormals. An integer sum includes C before a
single round to nearest, ties to even. Exact zero becomes +0, underflow to
zero preserves the sign of a nonzero sum, overflow gives signed infinity.
NaN or infinity in a consumed operand aborts, including an overflow fed back
as C. Mixed forms in one warp abort. This is not how a GB10 adds: that is
in [mma_gb10](../mma_gb10/README.md), and `emu::mma_fp16` follows it. At
C = 2^-30, adding 2^30 and -2^30 loses C there.

## What the checks settle

- Python scatters dense inputs by the inverse layout, computes scalar dot
  products in units of 2^-298 and searches adjacent FP32 encodings. C++ uses
  units of 2^-266 and rounds by retained, guard and sticky bits.
- For the small integer cases, every partial sum has magnitude at most
  16 × 7 × 7 + 127 = 911, so every FP32 grouping is exact in value.
  Both formats represent the operands exactly. Each K slot is isolated.
  Swapping A rows, swapping B columns or dropping the last product must
  disagree with the original answer in each of the three forms.
- At 1 + 2^-24 + 2^-24, serial FP32 nearest-even gives 1 and pairing
  the small terms first gives 1 + 2^-23. At 1 + 3 × 2^-24, nearest-even
  and truncation also differ. These examples rule out inferring device
  bits from the mathematical reference alone.
- No bound is established for complete kernels or for all device orders. That
  needs device evidence.
