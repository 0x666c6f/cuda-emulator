# Packed E2M1 negative 1.75 tie beside a positive neighbor

The inputs are the positive FP32 successor of 1.75 (`0x3fe00001`) and
exact negative 1.75 (`0xbfe00000`). Both orders run with every public
rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | c4 | 4c |
| Toward zero | b3 | 3b |
| Upward | b4 | 4b |
| Downward | c3 | 3c |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Moving the negative
tie one FP32 step toward zero changes only its nearest-even code.
The reference for that substitution is the CUDA capture in
`neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
