# Packed E2M1 FP32 neighbors of the zero-to-subnormal midpoint

The probe pairs the positive FP32 predecessor of `0.25` with the
negative FP32 value whose magnitude is the successor of `0.25`.
The FP32 encodings are `0x3e7fffff` and `0xbe800001`. Each pair runs in
both lane orders and every public rounding mode.

| Rounding | Positive neighbor first | Negative neighbor first |
| --- | --- | --- |
| Nearest-even | 90 | 09 |
| Toward zero | 80 | 08 |
| Upward | 81 | 18 |
| Downward | 90 | 09 |

Moving the positive input from just below to just above the midpoint
changes only the nearest-even words, to `0x91` and `0x19`. The two
signed zero codes and smallest subnormal codes are thus distinguishable
from the adjacent rounding cases.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference in `golden.hex`.
