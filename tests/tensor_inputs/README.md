# Tensor input operations on the CPU

Include `tensor_inputs.h` explicitly. The names below are in
`emu::tensor_inputs`.

| CPU operation | What it does |
|---|---|
| `e4m3x2_to_f16x2(codes)` | Two E4M3 codes to two FP16 values |
| `e4m3x2_to_bf16x2(codes)` | Two finite E4M3 codes to two BF16 values |
| `gather16(allocation, bytes, ptr)` | A 16-byte load, checked against its allocation |

The [PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
put the low source byte in the low result half. The source register is the
low 16 bits of `codes`. Signed zeros retain their sign. The smallest nonzero
magnitude is 2^-9 and the largest is 448. Every finite value fits exactly in
both target formats. Integer normalization therefore gives the same BF16
bits as a path from FP16 to FP32 to BF16 for these inputs. For FP16, codes 0x7f
and 0xff each expand to 0x7fff, leaving the other half independent.
The [GB10 capture](../fp8_gb10/README.md) fixes the bits for this
instruction on the measured device. The direct BF16 helper still rejects
either NaN code. The capture does not establish a BF16 NaN policy.

Pass the actual readable allocation and its byte extent to the load. A
16-byte piece may straddle a logical row. The complete piece must be aligned
and in bounds, including any padding. The load copies four words in order
on each call. The caller must supply valid storage and synchronize any
writers. The CPU test uses a marker for the cache hint and checks its
delivery. It models neither policy creation nor GPU cache or memory ordering.

## Checks

The default CTest suite checks all 65,536 FP16 pairs and all 64,516
finite BF16 pairs with and without ignored high bits. The raw GB10 replay
also sends every packed E4M3 expansion through the tensor helper with
nonzero upper bits. This includes 1,024 NaN elements across 1,020 pairs.
Nine subprocess tests check the BF16 refusals and invalid load arguments.
The load tests also read back changes to the source.

The scan regression uses a four-element key and query (1, 2, 0, 4).
Each key position takes the values 1, 2 and the two NaN codes while the
other three stay at 1. A NaN makes the dot product NaN, even for the zero
query component. The head then contributes positive zero after the scale
and maximum with zero. Replacing a NaN with zero earlier would leave a
positive contribution. This tests the arithmetic of one head on the CPU.
The full attention kernel and its scheduling are outside this test.
