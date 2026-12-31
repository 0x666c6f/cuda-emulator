# Packed E4M3 mixed-sign neighbors of the first rounding tie

This relocated test pairs the immediate FP32 neighbors of 2^-10 with
opposite signs. It covers both sign assignments and both lane orders
under each saturation setting. The two results are signed zero for the
lane below the tie in magnitude, and the first subnormal for the lane
above it. CUDA uses nearest-even for this API.

CUDA 13.5.1 host and GB10 produce the same four words with either
saturation setting. Replacing nearest-even with toward-zero changes
only the lane above the tie in magnitude, preserving the sign.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
