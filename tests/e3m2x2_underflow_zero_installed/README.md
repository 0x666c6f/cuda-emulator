# Packed E3M2 negative zero beside an underflow midpoint neighbor

The FP32 inputs are negative zero (`0x80000000`) and the first value above
the E3M2 zero-to-subnormal midpoint of 0.03125 (`0x3d000001`). Each public
rounding mode runs both lane orders.

| Rounding | Negative zero first | Negative zero second |
| --- | --- | --- |
| Nearest-even | 0120 | 2001 |
| Toward zero | 0020 | 2000 |
| Upward | 0120 | 2001 |
| Downward | 0020 | 2000 |

CUDA 13.5.1 host and GB10 agree on the golden words. Substituting positive
zero clears only bit 5 of the zero lane, in both orders and all modes.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
