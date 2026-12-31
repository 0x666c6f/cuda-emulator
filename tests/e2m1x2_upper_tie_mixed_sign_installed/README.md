# Packed E2M1 upper midpoint beside an opposite-sign neighbor

The inputs are the exact positive midpoint 5.0 (`0x40a00000`) and the
negative FP32 input immediately below 5.0 in magnitude (`0xc09fffff`).
Each public rounding mode runs both lane orders.

| Rounding | Positive midpoint first | Negative neighbor first |
| --- | --- | --- |
| Nearest-even | e6 | 6e |
| Toward zero | e6 | 6e |
| Upward | e7 | 7e |
| Downward | f6 | 6f |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Moving the positive
midpoint one FP32 step upward changes only the nearest-even pair to
`e7 7e`. All directed rounding results retain their original bytes.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
