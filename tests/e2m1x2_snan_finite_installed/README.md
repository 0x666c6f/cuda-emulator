# Packed E2M1 signaling NaN beside a finite rounding neighbor

The FP32 inputs are a negative signaling NaN (`0xff800001`) and the first
value above the 1.25 midpoint (`0x3fa00001`). Each public rounding
mode runs both lane orders.

| Rounding | NaN first | NaN second |
| --- | --- | --- |
| Nearest-even | 37 | 73 |
| Toward zero | 27 | 72 |
| Upward | 37 | 73 |
| Downward | 27 | 72 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Exchanging upward
and downward rounding changes only the finite lane in both orders.
The NaN lane encodes as positive MAXNORM (`0x7`) throughout.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
