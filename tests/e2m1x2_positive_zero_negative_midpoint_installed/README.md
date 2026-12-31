# Packed E2M1 positive zero beside the exact negative 1.25 midpoint

The FP32 inputs are positive zero (`0x00000000`) and the exact midpoint
between -1.0 and -1.5 (`0xbfa00000`). Each public rounding mode runs
both lane orders.

| Rounding | Zero first | Midpoint first |
| --- | --- | --- |
| Nearest-even | a0 | 0a |
| Toward zero | a0 | 0a |
| Upward | a0 | 0a |
| Downward | b0 | 0b |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Exchanging upward
and downward rounding changes only the finite nibble in both orders.
The positive-zero nibble stays at `0x0`.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
