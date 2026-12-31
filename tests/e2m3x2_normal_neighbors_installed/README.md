# Packed E2M3 FP32 neighbors of the normal-transition midpoint

The existing packed boundary test covers the positive neighbor below
`0.9375` paired with the negative neighbor above it in magnitude. This test
adds the reverse order and both lane orders of the other sign pairing.
Each pair uses the immediately adjacent FP32 values in magnitude.

The rows below list the packed hexadecimal words in probe order.

| Rounding | Reverse of existing pair | Positive above, negative below | Negative below, positive above |
| --- | --- | --- | --- |
| Nearest-even | 0728 | 2708 | 0827 |
| Toward zero | 0727 | 2707 | 0727 |
| Upward | 0827 | 2708 | 0827 |
| Downward | 0728 | 2807 | 0728 |

The installed test replays the twelve words from CUDA 13.5.1 host and GB10
in `golden.hex`. The deliberately reversed directed-rounding logic swaps
only the upward and downward blocks. Build `neighbors.cu` with
`nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate the capture.
The same source builds as C++17 against CUDA toolkit headers for the host
comparison.
