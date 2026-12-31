# Packed E2M1 negative-below and positive-above underflow neighbors

The negative FP32 input has a magnitude immediately below 0.25, and the
positive input is immediately above 0.25. The inputs have raw bits
`0xbe7fffff` and `0x3e800001`. Each rounding mode runs both lane orders.

| Rounding | Negative input first | Positive input first |
| --- | --- | --- |
| Nearest-even | 18 | 81 |
| Toward zero | 08 | 80 |
| Upward | 18 | 81 |
| Downward | 09 | 90 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Moving the negative
input one neighbor farther from zero across the midpoint in magnitude
changes only nearest-even, to `19 91`.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
