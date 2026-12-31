# Packed E2M3 FP32 overflow beside the opposite-sign finite maximum

The probe pairs signed `8.0`, the first power of two outside E2M3's finite
range, with the opposite-signed `7.5` finite maximum. Both sign assignments
run in both lane orders for all four CUDA rounding modes.

CUDA saturates the out-of-range lane to the largest finite value of the
same sign. The exact finite maximum in the other lane encodes unchanged.
Each rounding mode produces `0x3f1f`, `0x1f3f`, `0x3f1f`, and `0x1f3f`
in probe order. Lowering the overflow clamp by one code changes those
words to `0x3f1e`, `0x1e3f`, `0x3e1f`, and `0x1f3e`, changing only the
overflowing lanes.

Compile `overflow.cu` as C++17 against CUDA 13.5.1 to regenerate the host
reference. Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to
regenerate the hardware reference in `golden.hex`. The two outputs match.
