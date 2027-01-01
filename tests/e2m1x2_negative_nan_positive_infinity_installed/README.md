# Packed E2M1 negative quiet NaN beside positive infinity

Pair negative quiet NaN (`0xffc00000`) with positive infinity
(`0x7f800000`), first with NaN in the low lane and then with infinity in
the low lane. CUDA 13.5.1 host and GB10 return `77 77` in every rounding
mode. Both inputs convert to the positive finite-limit code.

Reducing the NaN conversion code in the relocated header gives `76 67`.
An independent infinity-sign fault gives `f7 7f`. Each fault alters
only its corresponding lane, even though the nominal bytes are equal.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
