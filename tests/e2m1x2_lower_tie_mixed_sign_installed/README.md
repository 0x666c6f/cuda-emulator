# Packed E2M1 lower midpoint beside an opposite-sign neighbor

The inputs are the exact positive midpoint +0.25 (`0x3e800000`) and
the first FP32 value below -0.25 (`0xbe800001`). Each public rounding
mode runs both lane orders.

| Rounding | Positive midpoint first | Negative neighbor first |
| --- | --- | --- |
| Nearest-even | 90 | 09 |
| Toward zero | 80 | 08 |
| Upward | 81 | 18 |
| Downward | 90 | 09 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Toward zero preserves
the positive and negative zero encodings (nibbles `0x0` and `0x8`).
Moving the positive midpoint one FP32 step above 0.25 changes only
the nearest-even pair to `91 19`.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
