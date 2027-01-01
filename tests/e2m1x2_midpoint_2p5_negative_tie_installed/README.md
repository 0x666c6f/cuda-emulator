# Packed E2M1 negative 2.5 tie beside a positive neighbor

The inputs are the positive FP32 successor of 2.5 (`0x40200001`) and
exact negative 2.5 (`0xc0200000`). Both orders run with every public
rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | c5 | 5c |
| Toward zero | c4 | 4c |
| Upward | c5 | 5c |
| Downward | d4 | 4d |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Moving the negative
tie one FP32 step farther from zero changes only its nearest-even code.
The reference for that substitution is the retained CUDA capture in
`neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
