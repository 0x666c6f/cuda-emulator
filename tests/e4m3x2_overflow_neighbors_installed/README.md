# Packed E4M3 FP32 neighbors bracketing the overflow midpoint

The probe pairs the immediate FP32 predecessor of 464 with the
opposite-sign successor in magnitude. It runs both sign pairings and both
lane orders with the public nearest-even API.

| Saturation | Positive predecessor, negative successor | Reversed | Positive successor, negative predecessor | Reversed |
| --- | --- | --- | --- | --- |
| None | ff7e | 7eff | fe7f | 7ffe |
| Finite | fe7e | 7efe | fe7e | 7efe |

CUDA 13.5.1 host and GB10 agree on the golden words. Forcing finite
saturation changes only the signed NaN in each of the four unsaturated
words. The finite neighbor and explicitly saturated words retain their
original encodings.

Compile `overflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
