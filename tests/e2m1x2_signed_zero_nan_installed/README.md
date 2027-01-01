# Packed E2M1 signed zero beside an opposite-sign quiet NaN

Pair negative zero with positive quiet NaN (`0x7fc12345`) and positive
zero with negative quiet NaN (`0xffc12345`). Both pairs run zero-first
and NaN-first under every rounding mode. CUDA 13.5.1 host and GB10
return `78 87 70 07` in each mode. Both NaNs use the positive finite-limit
code `7`.

Replacing negative zero with positive zero changes only the first two
bytes to `70 07`. A separate fault in the relocated header keeps the
NaN sign, which changes only the last two bytes to `f0 0f`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
