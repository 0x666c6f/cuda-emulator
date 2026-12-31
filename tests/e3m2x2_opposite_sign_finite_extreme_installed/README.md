# Packed E3M2 opposite-sign FP32 maximum finite inputs

The installed packed-specials test covers positive maximum finite
first and negative maximum finite second. This fixture adds the
reverse order, `0xff7fffff` then `0x7f7fffff`.

CUDA 13.5.1 host and GB10 return `1f3f` in every rounding mode. The
negative lane clamps to code `3f` and the positive lane to code `1f`.
Reducing only the positive finite clamp in the relocated header
changes the word to `1e3f`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
