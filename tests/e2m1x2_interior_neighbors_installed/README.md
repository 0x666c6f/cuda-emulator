# Packed E2M1 opposite-sign neighbors of 1.75

The positive input is the FP32 predecessor of 1.75 (`0x3fdfffff`).
The negative input is immediately above 1.75 in magnitude (`0xbfe00001`).
Both orders run with every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | c3 | 3c |
| Toward zero | b3 | 3b |
| Upward | b4 | 4b |
| Downward | c3 | 3c |

CUDA 13.5.1 host and GB10 return the same eight bytes. Substituting
toward-zero for nearest-even changes only the negative input's code in
the first two bytes.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
