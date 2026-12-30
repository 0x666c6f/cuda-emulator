# Packed E2M1 signed zero beside the exact first tie

The two pairs are negative zero with +0.25 and positive zero with
-0.25. For each rounding mode, both pairs run zero-first and then
tie-first.

| Rounding | Negative zero with +0.25 | Positive zero with -0.25 |
| --- | --- | --- |
| Nearest-even | 08 80 | 80 08 |
| Toward zero | 08 80 | 80 08 |
| Upward | 18 81 | 80 08 |
| Downward | 08 80 | 90 09 |

CUDA 13.5.1 host and GB10 agree on every byte. Moving the tie one FP32
step away from zero in each pair changes only the finite input's
nearest-even code. The zero input and all other rounding results
stay fixed. The corresponding CUDA reference is in `neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
