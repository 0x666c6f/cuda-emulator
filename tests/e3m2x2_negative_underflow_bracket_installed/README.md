# Packed E3M2 negative FP32 inputs bracketing the underflow midpoint

The inputs are negative FP32 values whose magnitudes are immediately below
and above the E3M2 zero-to-subnormal midpoint, 0.03125. Their raw bits are
`0xbcffffff` and `0xbd000001`. Each public rounding mode runs both orders.

| Rounding | Smaller magnitude first | Larger magnitude first |
| --- | --- | --- |
| Nearest-even | 2120 | 2021 |
| Toward zero | 2020 | 2020 |
| Upward | 2020 | 2020 |
| Downward | 2121 | 2121 |

CUDA 13.5.1 host and GB10 agree on the golden words. Reversing upward and
downward rounding exchanges exactly those two pairs of words.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
