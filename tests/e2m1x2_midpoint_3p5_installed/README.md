# Packed E2M1 opposite-sign neighbors of 3.5

The positive input is the FP32 predecessor of 3.5 (`0x405fffff`).
The negative input is immediately above 3.5 in magnitude (`0xc0600001`).
Both orders run with every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | e5 | 5e |
| Toward zero | d5 | 5d |
| Upward | d6 | 6d |
| Downward | e5 | 5e |

CUDA 13.5.1 host and GB10 return the same eight bytes. Substituting
toward-zero for nearest-even changes only the negative input's code in
the first two bytes.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
