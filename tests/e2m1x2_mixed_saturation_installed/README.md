# Packed E2M1 finite overflow beside an opposite-sign rounding neighbor

The float inputs are the first FP32 value above the E2M1 finite maximum of
6.0 (`0x40c00001`) and the first negative FP32 value past 1.25 in magnitude
(`0xbfa00001`). Each public rounding mode runs both lane orders.

| Rounding | Overflow first | Overflow second |
| --- | --- | --- |
| Nearest-even | b7 | 7b |
| Toward zero | a7 | 7a |
| Upward | a7 | 7a |
| Downward | b7 | 7b |

The overflow lane is `0x7` throughout. CUDA 13.5.1 host and GB10 agree on
the golden bytes. Exchanging upward and downward rounding swaps only those
two result blocks.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
