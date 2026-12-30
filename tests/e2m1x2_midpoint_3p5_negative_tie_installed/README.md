# Packed E2M1 negative 3.5 tie beside a positive neighbor

The inputs are the positive FP32 successor of 3.5 (`0x40600001`) and
exact negative 3.5 (`0xc0600000`). The fixture
exercises both lane orders under every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | e6 | 6e |
| Toward zero | d5 | 5d |
| Upward | d6 | 6d |
| Downward | e5 | 5e |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Substituting
upward for nearest-even changes only the negative lane in the first
two results. Moving the negative input one FP32 step toward zero has the same
effect. The one-step comparison uses the retained CUDA host and GB10
capture in `neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
