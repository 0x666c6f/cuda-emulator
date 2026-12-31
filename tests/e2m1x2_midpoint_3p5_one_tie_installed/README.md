# Packed E2M1 positive 3.5 tie beside a negative neighbor

The inputs are exact positive 3.5 (`0x40600000`) and the negative FP32
value immediately above 3.5 in magnitude (`0xc0600001`). The fixture
exercises both lane orders under every public rounding mode.

| Rounding | Positive first | Negative first |
| --- | --- | --- |
| Nearest-even | e6 | 6e |
| Toward zero | d5 | 5d |
| Upward | d6 | 6d |
| Downward | e5 | 5e |

CUDA 13.5.1 host and GB10 agree on the golden bytes. Substituting
downward for nearest-even changes only the positive lane in the first
two results. Moving the positive input one FP32 step down has the same
effect. The one-step comparison uses the retained CUDA host and GB10
capture in `neighbor.hex`.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
