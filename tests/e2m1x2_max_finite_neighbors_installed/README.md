# Packed E2M1 opposite-sign neighbors of the finite limit

Pair the positive FP32 predecessor of 6.0 with the negative successor
in magnitude, and the positive successor with the negative predecessor
in magnitude. Each pair runs positive-first and then negative-first
for every rounding mode.

| Rounding | Positive magnitude below 6.0 | Positive magnitude above 6.0 |
| --- | --- | --- |
| Nearest-even | f7 7f | f7 7f |
| Toward zero | f6 6f | e7 7e |
| Upward | f7 7f | e7 7e |
| Downward | f6 6f | f7 7f |

CUDA 13.5.1 host and GB10 agree on every byte. The overflowing lane
always clamps to the signed finite limit. Swapping the input lane
assignments must exchange the two nibbles in every byte.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
