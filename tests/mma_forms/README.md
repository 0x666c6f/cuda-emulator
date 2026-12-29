# The matrix products of a GB10, by their PTX names

[mma_sync.h](../../emu/mma_sync.h) runs `mma.sync`, `mma.sp.sync` and `mma.sp::ordered_metadata.sync`. The syntax blocks of the
[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), sections 9.7.16.5.14 and 9.7.16.6.3, have 450 names.
An `sm_121a` takes 360 of them, and `ptxas` 13.5 takes 8 more: `.kind::f8f6f4` with m16n8k16, for `e4m3` and `e5m2`, writes the instruction that the name without `.kind` has.
The emulator gives the same bits as a GB10 for all 368. The other 90 do not compile, or stop with the reason.
[The scope page](../../docs/CUDA_SCOPE.md#every-matrix-product-by-its-ptx-name) has the list.

## The rule

PTX leaves the order and the rounding of the sum open. A GB10 has one rule for each kind of number. For one element of D = C + Σ a·b:

| Numbers | Rule |
|---|---|
| `f16`, `bf16`, `tf32`, `e4m3`, `e5m2`, `e3m2`, `e2m3`, `e2m1` in a byte | C and each product are the addends. The exponent of a product is the sum of those of its factors and scales. It is not normalized, so 1.5 · 1.5 has 0. `top` is the largest exponent of the addends that are not 0, and at least −133. What an addend has below 2^(top − 25) is cut off, the rest is added exactly. An FP32 D cuts the sum off to 24 bits toward zero, an FP16 D rounds it to nearest even |
| `e2m1` of 4 bits with block scales | The same with four sums of 16 neighbouring products (as stored, if A is sparse) in place of the products. Each is exact and has the exponent of its scales. The cut is at 2^(top − 35), and `top` is at least −139. A sum counts for `top` if one of its products is not 0, even if they cancel |
| `f64` | C + a₀b₀ + a₁b₁ + … in this order, each step fused and rounded once, in all four rounding modes |
| `u8`, `s8`, `u4`, `s4`, `b1` | The exact sum, then its low 32 bits, or the nearest end with `.satfinite` |
| `f16` with m8n8k4 | The chip has no such instruction. The assembler writes scalar FP32 steps: for an FP32 D, c + fma(a₃, b₃, fma(a₂, b₂, fma(a₁, b₁, a₀·b₀ + 0))); for an FP16 D, (c + fma(a₁, b₁, a₀·b₀)) + fma(a₃, b₃, a₂·b₂), then rounded to FP16 |

What follows from no rule of IEEE 754:

- A result of 0 is +0, also where a negative sum is cut off to nothing. The exceptions are `f64` and m8n8k4.
- A subnormal number has the exponent of the least normal one. FP32 and FP16 results keep their subnormal numbers.
- A NaN, 0 · ∞, ∞ − ∞ and a scale that is a NaN give one NaN: 7fffffff, or 7fff in FP16. The scale does so over zeros too. For `f64`, a NaN of b comes first, then that
  of the sum so far, then that of a. It comes out quiet with its sign and other bits. A new one is fff8000000000000.
- `tf32` does not see the low 13 bits of a register. The two highest bits of an `e3m2` or `e2m3` byte count for nothing.
- An `e2m1` element in a byte is read as `e2m3`: the two bits below it, which PTX leaves unused, are more of its mantissa.
- The highest bit of a `ue4m3` scale counts for nothing.

## Where the elements are

Lane 4g + t has row g of A (of 16 rows g and g + 8, in turn), column g of B, and of C and D the columns 2t and 2t + 1. Its registers go through K in steps of four lanes.

The PTX ISA shows the metadata of a sparse A in pictures. As a GB10 reads it, with four bits for each chunk of K:

| Elements | Lane and bits for chunk j of row g + 8h |
|---|---|
| 16 bits or more | j < 4: lane 4g + s, bits 16h + 4j. With two words a row, chunk j is in lane 4g + 2s + ⌊j/4⌋ at 16h + 4(j mod 4) |
| 8 and 4 bits | lane 4g + h + 2(s + ⌊j/8⌋), bits 4(j mod 8) |

Here s is the sparsity selector. The two indices of a chunk are in the low two bits and the next two. For `tf32` a chunk is two columns: 4 takes the first and 14 the second.
`mma.sp` allows them in any order. The assembler puts them in order for `f16`, `u8`, `s8`, `u4` and `s4`. For `bf16`, `tf32`, `e4m3` and `e5m2` it does not, and then a GB10
takes a first index of 3 as 2, and a second of 0 as 1. So legal metadata gives another column than the PTX ISA says. The emulator gives what the GB10 gives.

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `device` | 495 digests of a GB10 over 11,481,088 words: the 432 pairs of an instruction and a sparsity selector on 144 cases each, with all scale selectors in turn. Then every pair of elements for 58 instructions with 8 bits, and every pair of scales for five |
| `oracle` | 880 of the cases worked out again in Python's whole numbers by `oracle.py`, which shares nothing with the emulator. Eleven other rules must each miss some: 24 and 26 bits, floors one off, FP32 to nearest, FP16 cut off, sums of 8, zeros that count, `f64` from the last product |
| `names` | The 450 names and 50 beside them, taken or not as by the assembler, and the registers of each operand. 18 more that must not pass |
| `stops` | 16 calls that must stop, each with its words |

The cases of [cases.h](cases.h) come in sixteen kinds: zeros, infinities, NaNs and the ends of the subnormal and normal numbers; one product a row; any bits; products around the cut; zeros over small
products; tiny and huge ones; twins that cancel; ties of FP16; and four kinds that show the grid of the sum: products around the cut under C, or under a product that is
taken away again, the smallest numbers of FP32 around the lowest cut, and a C that takes the whole sum away but for what it cannot hold.

On 29 December 2026 one GB10 (`sm_121a`, CUDA 13.5, driver 580) gave the digests. Four more captures with other numbers have 1,000 cases for each of the 424 pairs.
All 216,170,496 words are the same. `python3 -IB tests/mma_forms/falsify.py` builds 29 copies of the emulator with one fault each, and the digests notice each in the types meant for it. CTest does not run it.

Not compared: metadata and selectors that the PTX ISA leaves undefined, which stop here; and exceptions or timing.

With a CUDA toolkit and a GB10, from this folder:

```sh
python3 -IB forms.py > kernels.inc
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -I. -I../../emu capture.cu -o capture
python3 -IB check.py lines > lines && ./capture lines words        # lines 1000 7: other numbers, with seed 7
python3 -IB check.py PROGRAM digests words | diff - <(tail -n +2 gb10.txt)    # PROGRAM is mma_forms of the CMake build
```
