# Packed E2M3 positive FP32 neighbors bracketing the underflow midpoint

The inputs are the two positive FP32 neighbors immediately below and above
the E2M3 zero-to-subnormal midpoint, 0.0625. Their raw bits are
`0x3d7fffff` and `0x3d800001`. Each public rounding mode runs both orders.

| Rounding | Lower neighbor first | Upper neighbor first |
| --- | --- | --- |
| Nearest-even | 0100 | 0001 |
| Toward zero | 0000 | 0000 |
| Upward | 0101 | 0101 |
| Downward | 0000 | 0000 |

CUDA 13.5.1 host and GB10 agree on the golden words. Reversing upward and
downward rounding exchanges exactly those two pairs of words.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
