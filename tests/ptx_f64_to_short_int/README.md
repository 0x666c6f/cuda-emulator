# FP64 to narrow integers

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s8,u8}.f64` | Round and clip to 8 bits, then extend to the 16-bit destination register | Eight sampled column digests |
| `cvt.{rni,rzi,rmi,rpi}.{s16,u16}.f64` | Round and clip to the 16-bit destination range | Eight sampled column digests |

A NaN sets the top bit of the destination integer. With a 16-bit
destination register, the resulting words are `ff80` for signed bytes,
`0080` for unsigned bytes, and `8000` for either 16-bit integer type.
See [PTX ISA conversion][cvt].

GB10 gate 1542, CUDA 13.5.1, sm_121a. Each form checks 65,536 sampled inputs
including subnormals, integer boundaries, infinities, and both NaN signs
with sampled quiet and signaling payloads. Normal and low-optimization
native captures agree. Replacing the NaN sentinel with zero changes 8,197
rows. The two rounding mutations change 6,178 and 22,584 rows. Each
mutation changes only its own column. NVCC and strict lowering reject the
tested finite saturation and FTZ spellings.

Build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through gpuq from `normal-out`. Repeat with `-Xptxas=-O0` and `-DMUTANT`
from `low-out` and `mutant-out`. Run `python3 -B freeze.py <capture-directory>`
to check the independent oracle and emit the digests. CTest replays those
digests.

[cvt]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt
