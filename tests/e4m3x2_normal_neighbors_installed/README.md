# Packed E4M3 FP32 neighbors of the normal-transition midpoint

The fixture uses the FP32 values immediately below and above the exact
midpoint `15 * 2^-10` in magnitude. It pairs a positive low-magnitude neighbor
with a negative high-magnitude neighbor, then pairs a positive high-magnitude
neighbor with a negative low-magnitude neighbor. Each pair runs in both lane
orders and with both public saturation settings.

CUDA 13.5.1 host and GB10 return `0x8807`, `0x0788`, `0x8708`, and
`0x0887` for each setting. The installed test compares all eight words
against `golden.hex`. The API uses nearest-even. A deliberate toward-zero
fault turns the high-magnitude result in each word into the largest
subnormal, with the original sign and lane preserved.

Build `neighbors.cu` with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and
run on GB10 to regenerate the reference. The same source builds as C++17
against the CUDA toolkit headers to regenerate the host comparison.
