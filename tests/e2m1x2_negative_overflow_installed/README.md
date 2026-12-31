# Packed E2M1 negative overflow beside a positive rounding neighbor

The float inputs are the first FP32 value below the E2M1 finite minimum
of -6.0 (`0xc0c00001`) and the first FP32 value above 1.25
(`0x3fa00001`). Each public rounding mode runs both lane orders.

| Rounding | Overflow first | Overflow second |
| --- | --- | --- |
| Nearest-even | 3f | f3 |
| Toward zero | 2f | f2 |
| Upward | 3f | f3 |
| Downward | 2f | f2 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Exchanging upward
and downward rounding changes only the positive lane in both orders.
The overflow lane stays at `0xf`.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
