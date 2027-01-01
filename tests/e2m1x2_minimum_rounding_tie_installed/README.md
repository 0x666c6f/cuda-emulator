# Packed E2M1 positive and negative first rounding ties

The FP32 words `0x3e800000` and `0xbe800000` are exactly +0.25 and
-0.25, halfway between signed zero and the first nonzero values.
Each mode runs positive-first and then negative-first.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | 80 | 08 |
| Toward zero | 80 | 08 |
| Upward | 81 | 18 |
| Downward | 90 | 09 |

CUDA 13.5.1 host and GB10 agree on every byte. Substituting upward
for nearest-even makes only the positive lane nonzero. An independent
downward substitution makes only the negative lane nonzero. Each
control leaves the other rounding blocks intact.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
