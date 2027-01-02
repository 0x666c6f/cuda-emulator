# Packed E2M3 positive underflow tie beside a negative FP32 successor

The probe pairs the exact positive zero-to-subnormal midpoint `0.0625`
with `0xbd800001`, the negative FP32 value immediately farther from zero.
It runs both lane orders under all four CUDA rounding modes.

| Rounding | Positive tie first | Negative successor first |
| --- | --- | --- |
| Nearest-even | 2100 | 0021 |
| Toward zero | 2000 | 0020 |
| Upward | 2001 | 0120 |
| Downward | 2100 | 0021 |

The E2M3 codes `0x00` and `0x20` preserve the two zero signs, while
`0x01` and `0x21` encode the smallest signed nonzero magnitudes. Reversing
the directed-rounding logic swaps only the upward and downward blocks.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 to regenerate the host
reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to
regenerate the hardware reference in `golden.hex`.
