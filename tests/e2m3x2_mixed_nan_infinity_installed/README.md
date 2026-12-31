# Packed E2M3 opposite-sign quiet NaN and infinity

The installed FP6 packed-specials test covers positive quiet NaN
first and negative infinity second. This fixture adds its reverse
and both orders of negative quiet NaN paired with positive infinity.

| First input | Second input | Word in each rounding mode |
| --- | --- | --- |
| Negative infinity | Positive quiet NaN | 1f3f |
| Negative quiet NaN | Positive infinity | 1f1f |
| Positive infinity | Negative quiet NaN | 1f1f |

CUDA 13.5.1 host and GB10 use code `1f` for both quiet NaNs and
preserve the infinity sign. Reducing the NaN conversion code in the
relocated header changes only the NaN lane. Independently flipping the
infinity sign changes only the infinity lane.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
