# Packed E3M2 FP32 NaN beside a negative finite midpoint

The probe pairs the negative quiet NaN encoding `0xffc12345` with
`-1.125`, the exact midpoint between `-1.0` and `-1.25`. It runs both
lane orders in all four rounding modes. CUDA converts the NaN to the
positive finite maximum `0x1f`. The finite lane becomes `0x2d` under
downward rounding and `0x2c` in the other modes.

With the NaN in the low lane, the packed words are `0x2c1f` for
nearest-even, toward zero, and upward, and `0x2d1f` for downward.
Reversing the input order produces `0x1f2c` and `0x1f2d` respectively.
The deliberate lane swap exchanges exactly these orders within each mode.

Compile `nan-midpoint.cu` as C++17 against CUDA 13.5.1 to regenerate the
host reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on
GB10 to regenerate the hardware reference in `golden.hex`.
