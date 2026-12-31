# Packed E2M1 FP32 neighbors of the normal-transition midpoint

The probe uses the FP32 values immediately below and above the midpoint
`0.75` in magnitude. It pairs a positive low-magnitude neighbor with a
negative high-magnitude neighbor, then pairs a positive high-magnitude
neighbor with a negative low-magnitude neighbor. Each pair runs in both
lane orders.

| Rounding | First pair | Reversed | Second pair | Reversed |
| --- | --- | --- | --- | --- |
| Nearest-even | a1 | 1a | 92 | 29 |
| Toward zero | 91 | 19 | 91 | 19 |
| Upward | 92 | 29 | 92 | 29 |
| Downward | a1 | 1a | a1 | 1a |

The installed test compares all 16 bytes against the exact CUDA 13.5.1
host and GB10 reference in `golden.hex`. Substituting upward for downward
and vice versa exchanges the two directed-rounding blocks.

Build `neighbors.cu` with `nvcc -std=c++17 -arch=sm_121a` and run on GB10
to regenerate the capture. Compile the same source as C++17 against CUDA
toolkit headers for the host comparison.
