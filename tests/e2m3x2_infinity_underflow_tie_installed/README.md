# Packed E2M3 negative infinity beside a positive underflow tie

The probe pairs negative FP32 infinity with the exact positive midpoint
`0.0625` between zero and the smallest E2M3 subnormal, `0.125`. Each
pair runs in both lane orders and every public rounding mode.

| Rounding | Positive midpoint first | Negative infinity first |
| --- | --- | --- |
| Nearest-even | 3f00 | 003f |
| Toward zero | 3f00 | 003f |
| Upward | 3f01 | 013f |
| Downward | 3f00 | 003f |

The infinity lane always clamps to the negative finite maximum `0x3f`.
Lowering only the infinity clamp substitutes `0x3e` in that lane, while
the midpoint continues to yield `0x01` only with upward rounding.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 to regenerate the host
reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to
regenerate the hardware reference in `golden.hex`.
