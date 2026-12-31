# FP32 to 16-bit integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s16,u16}.f32` | Round FP32 and clip to the signed or unsigned destination range | Eight sampled column digests |
| `cvt.{rni,rzi,rmi,rpi}.ftz.{s16,u16}.f32` | Flush input subnormals to zero before rounding and clipping | Eight sampled column digests |

GB10 gate 1510, CUDA 13.5.1, sm_121a. Each form checks 65,536 sampled inputs
including signed zeros, subnormals, integer boundaries, infinities, and
both NaN signs and sampled payloads. Normal and low-optimization native
captures agree. Changing signed nearest-even rounding to toward-zero
changes 2,574 rows. Removing FTZ from unsigned round-up changes 10,265
rows. NVCC and strict lowering reject the tested floating rounding and
finite saturation modifiers.

Build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through gpuq from `normal-out`. Repeat with `-Xptxas=-O0` and `-DMUTANT`
from `low-out` and `mutant-out`. Run `python3 -B freeze.py <capture-directory>`
to check the independent oracle and emit the digests. CTest replays those
digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
