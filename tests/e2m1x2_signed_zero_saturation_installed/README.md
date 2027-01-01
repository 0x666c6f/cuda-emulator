# Packed E2M1 signed zero beside finite overflow

Pair negative zero with the first FP32 value above +6.0 and positive
zero with the first FP32 value below -6.0. Both pairs run zero-first
and finite-first under every rounding mode. CUDA 13.5.1 host and GB10
return `78 87 f0 0f` in each mode.

Replacing negative zero with positive zero clears only the sign in
its lane. A separate control moves each overflowing value to the
nearest FP32 value inside the finite limit, with both zeros still in
place. The in-range CUDA capture distinguishes saturation from
rounding in the affected lane.

| Rounding | In-range control bytes |
| --- | --- |
| Nearest-even | 78 87 f0 0f |
| Toward zero | 68 86 e0 0e |
| Upward | 78 87 e0 0e |
| Downward | 68 86 f0 0f |

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
