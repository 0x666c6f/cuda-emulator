# GB10 replay of 16-byte negative-Y layered surface writes

Spark A gate 1392 captured all 288 bytes of a 3×2×3 layered surface after each Clamp and Zero write at Y=-1 and Y=-2, X=16 bytes, layer 1. Clamp changes only the 16 bytes at (1,0,1). Zero preserves the seeded array. Each case starts with a freshly seeded array. The frozen CUDA source was compiled with `nvcc -std=c++17 -arch=sm_121a capture.cu -o capture` and run through the nonexclusive GPU gate.

Run `surface_2d_layered_clamp_y_low_write_uint4_installed` via CTest. It moves the installed package before building the consumer, then compares every backing byte and validates the capture against the seeded geometry. A bit flip in a preceding-layer capture word must fail. Separate CPU checks corrupt each of the two preceding-layer elements that an unchecked write would hit, and each unpadded 64-byte guard. All four corruptions must be detected.
