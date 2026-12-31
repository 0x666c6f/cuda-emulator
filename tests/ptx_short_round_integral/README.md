# Integral-valued FP16 and BF16 rounding

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.f16.f16` | Round to an integral value encoded as FP16 | Four exhaustive digests |
| `cvt.{rni,rzi,rmi,rpi}.sat.f16.f16` | Round and clamp to [0,1] in FP16 | Four exhaustive digests |
| `cvt.{rni,rzi,rmi,rpi}.bf16.bf16` | Round to an integral value encoded as BF16 | Four exhaustive digests |

GB10 gate 1509, CUDA 13.5.1, sm_121a. Each form checks all 65,536 input
words. Unsaturated variants preserve the sign when rounding to zero,
preserve infinities and canonicalize NaNs. Saturated FP16 maps NaNs and
negative zeros to positive zero. Native optimization levels agree.
Removing FP16 saturation changes 49,664 rows. Changing BF16 down to up
changes 34,048 rows. NVCC and strict lowering reject tested BF16 saturation
and FTZ variants.

Build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through gpuq from `normal-out`. Repeat with `-Xptxas=-O0` and `-DMUTANT`
from `low-out` and `mutant-out`. Run `python3 -B freeze.py <capture-directory>`
to check the independent oracle and emit the digests. CTest replays those
digests.

[PTX ISA conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
