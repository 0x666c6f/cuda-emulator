# Packed E3M2 opposite-sign FP32 neighbors of the underflow midpoint

The negative input has a magnitude immediately below 0.03125. The positive
input is immediately above 0.03125. Their FP32 words are `0xbcffffff` and
`0x3d000001`. Each public rounding mode runs both lane orders.

| Rounding | Negative input first | Positive input first |
| --- | --- | --- |
| Nearest-even | 0120 | 2001 |
| Toward zero | 0020 | 2000 |
| Upward | 0120 | 2001 |
| Downward | 0021 | 2100 |

CUDA 13.5.1 host and GB10 agree on the golden words. Swapping upward and
downward rounding exchanges exactly those two pairs of words.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
