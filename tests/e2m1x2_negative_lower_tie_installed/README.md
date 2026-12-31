# Packed E2M1 negative lower midpoint beside a positive neighbor

The inputs are the exact negative midpoint -0.25 (`0xbe800000`) and
the first FP32 value above +0.25 (`0x3e800001`). Each public rounding
mode runs both lane orders.

| Rounding | Negative midpoint first | Positive neighbor first |
| --- | --- | --- |
| Nearest-even | 18 | 81 |
| Toward zero | 08 | 80 |
| Upward | 18 | 81 |
| Downward | 09 | 90 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Toward zero preserves
the negative and positive zero encodings (nibbles `0x8` and `0x0`).
Moving the negative midpoint one FP32 step farther from zero changes only
the nearest-even pair to `19 91`.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
