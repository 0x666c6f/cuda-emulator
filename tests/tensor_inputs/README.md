# Tensor input operations on the CPU

Include `tensor_inputs.h` explicitly. The names below are in
`emu::tensor_inputs`.

| CPU operation | What it does |
|---|---|
| `e4m3x2_to_f16x2(codes)` | Two E4M3 codes to two FP16 values |
| `e4m3x2_to_bf16x2(codes)` | Two E4M3 codes to two BF16 values |
| `gather16(allocation, bytes, ptr)` | A 16-byte load, checked against its allocation |

The [PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
put the low source byte in the low result half. The source register is the
low 16 bits of `codes`. Signed zeros retain their sign. The smallest nonzero
magnitude is 2^-9 and the largest is 448. Every finite value fits exactly in
both target formats. Integer normalization therefore gives the same BF16
bits as a path from FP16 to FP32 to BF16 for these inputs. Codes 0x7f
and 0xff abort in either position. No NaN payload or general FP32 conversion
rule is inferred.

Pass the actual readable allocation and its byte extent to the load. A
16-byte piece may straddle a logical row. The complete piece must be aligned
and in bounds, including any padding. The load copies four words in order
on each call. The caller must supply valid storage and synchronize any
writers. The CPU test uses a marker for the cache hint and checks its
delivery. It models neither policy creation nor GPU cache or memory ordering.

## Checks

The default CTest suite checks all 65,536 pair classifications, both widths
for 64,516 finite pairs with and without ignored high bits, and exact loads
before and after writes. Eleven subprocess tests require an abort with the
specific diagnostic for a NaN, invalid address or invalid extent.

Attention, tensor accumulation order, hardware rounding and a GPU are outside
this test.
