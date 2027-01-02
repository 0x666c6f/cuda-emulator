# Packed E2M1 positive 2.5 tie beside a negative neighbor

The inputs are exact positive 2.5 (`0x40200000`) and the negative FP32
value immediately above 2.5 in magnitude (`0xc0200001`). The fixture
exercises both lane orders under every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | d4 | 4d |
| Toward zero | c4 | 4c |
| Upward | c5 | 5c |
| Downward | d4 | 4d |

CUDA 12.5.1 host and GB10 agree on the golden bytes. Substituting
toward-zero for nearest-even changes only the negative lane, to give
`c4 4c`. Moving the positive tie up one FP32 step changes only the
positive lane, to give `d5 5d`. Both controls leave the directed and
toward-zero result blocks intact. The one-step capture is in `neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 12.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
