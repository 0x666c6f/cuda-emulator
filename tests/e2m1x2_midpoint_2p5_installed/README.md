# Packed E2M1 opposite-sign neighbors of 2.5

The positive input is the FP32 predecessor of 2.5 (`0x401fffff`).
The negative input is immediately above 2.5 in magnitude (`0xc0200001`).
Both orders run with every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | d4 | 4d |
| Toward zero | c4 | 4c |
| Upward | c5 | 5c |
| Downward | d4 | 4d |

CUDA 13.5.1 host and GB10 return the same eight bytes. Substituting
toward-zero for nearest-even changes only the negative input's code in
the first two bytes.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
