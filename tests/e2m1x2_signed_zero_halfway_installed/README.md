# Packed E2M1 negative zero beside the exact 1.25 midpoint

The FP32 inputs are negative zero (`0x80000000`) and the exact midpoint
between 1.0 and 1.5 (`0x3fa00000`). Each public rounding mode runs both
lane orders.

| Rounding | Negative zero first | Negative zero second |
| --- | --- | --- |
| Nearest-even | 28 | 82 |
| Toward zero | 28 | 82 |
| Upward | 38 | 83 |
| Downward | 28 | 82 |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Substituting
positive zero clears only the sign bit of the zero lane in all cases.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
