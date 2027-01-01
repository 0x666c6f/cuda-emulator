# Packed UE5M3 signed zero and midpoint

This consumer pairs negative zero with the exact 1.1875 midpoint in both lane orders. A separate set repeats every pair with positive zero. It covers double, float, half, and bfloat16 under both saturation options and all four rounding modes.

The 128 little-endian words in `gb10.hex` were captured on GB10 (`sm_121a`) using CUDA 13.5.1 (`nvcc 13.5.79`). CUDA host output matches the capture. Compile with `nvcc -std=c++17 -arch=sm_121a probe.cu -o probe` and run the executable through the GPU queue. The SHA-256 of the raw bytes is `c4b6e2b1b6de60a8ca5e68d44a489e8e69c445f8764c3ffb9930929dcf2bbedd`.

Both signs of zero yield `0x00`. Nearest-even gives the words `0x7a00` and `0x007a`. The relocated test checks that an injected negative-zero sign changes only the negative-zero lanes and that an injected float lane reversal changes only the float words.
