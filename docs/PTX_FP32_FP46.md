# FP32 to packed FP4 and FP6

The inline translator supports six native `sm_121a` forms from two FP32
registers. Each uses round-to-nearest-even and finite saturation, with or
without ReLU. The first FP32 operand supplies the upper element.
The E2M1x2 result uses one byte, with one nibble per element. The E2M3x2
and E3M2x2 results use two bytes and leave two high padding bits clear in
each byte.

The converter rounds directly from the binary32 encoding. The target
formats have no nonfinite encodings. Either sign of NaN maps to the
positive finite endpoint. Infinity maps to the endpoint with the input
sign. Without ReLU, negative zero and a negative result that rounds to
zero retain their sign. ReLU clears a converted lane with its sign bit
set. The translator rejects unsupported modifiers and improper operand
widths.

The replay visits every compact-format midpoint and its immediate FP32
neighbors, with both signs and in both positions of the pair. It also
checks signed zeros, FP32 subnormals, infinities, signaling and quiet
NaNs, and deterministic random input. Each panel contains 65,536 operand
pairs. The two lanes use different permutations of the input words.
The native source is compiled as a device image only, with
`-gencode arch=compute_121a,code=sm_121a` under CUDA 13.5.79. A generic
`compute_121` fallback is unable to assemble these instructions.

The six reference columns agree between default and unoptimized
assembler output. The mutant swaps the E2M3 operands and omits ReLU in
the E3M2 ReLU column. It changes 54,956 and 49,110 rows, respectively.
The CPU replay compares whole panels and per-form digests, then checks
that each mutant column has the intended relation to the unmutated
column. Strict translation rejects a PZO modifier and missing finite
saturation, both rejected by the native assembler.

[Native source](../tests/ptx_fp32_fp46/narrow.cu) ·
[Replay digests](../tests/ptx_fp32_fp46/gb10.json) ·
[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
