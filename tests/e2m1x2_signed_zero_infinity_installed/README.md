# Packed E2M1 signed zero beside opposite-sign infinity

The installed packed-specials test covers negative zero followed by
positive infinity and negative infinity followed by positive zero.
This fixture covers the missing reverse orders.

With the first input in the low nibble, CUDA 13.5.1 host and GB10
return `87` for positive infinity followed by negative zero and `f0`
for positive zero followed by negative infinity in each rounding mode.

Replacing negative zero with positive zero changes `87` to `07`.
A separate fault in the relocated header reduces the infinity clamp
by one code, changing `87 f0` to `86 e0` while keeping the zero signs.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
