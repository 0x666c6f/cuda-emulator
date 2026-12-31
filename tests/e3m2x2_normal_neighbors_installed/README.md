# Packed E3M2 FP32 neighbors of the normal-transition midpoint

The existing packed boundary test covers the positive neighbor below
`0.21875` paired with the negative neighbor above it in magnitude. This test
adds the reverse order and both lane orders of the other sign pairing.
Each pair uses the immediately adjacent FP32 values in magnitude.

The rows below list the packed hexadecimal words in probe order.

| Rounding | Reverse of existing pair | Positive above, negative below | Negative below, positive above |
| --- | --- | --- | --- |
| Nearest-even | 0324 | 2304 | 0423 |
| Toward zero | 0323 | 2303 | 0323 |
| Upward | 0423 | 2304 | 0423 |
| Downward | 0324 | 2403 | 0324 |

The installed test replays the twelve words from CUDA 13.5.1 host and GB10
in `golden.hex`. The deliberately reversed directed-rounding logic swaps
only the upward and downward blocks. Build `neighbors.cu` with
`nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate the capture.
The same source builds as C++17 against CUDA toolkit headers for the host
comparison.
