# Scalar FP16 and BF16 to 16-bit integers

Each row uses one of the 65,536 possible source register words.

| PTX form | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.{rni,rzi,rmi,rpi}.{s16,u16}.f16` | Widen half exactly, round and clamp to the destination's integer range | Eight exhaustive column digests in `gb10.json` |
| `cvt.{rni,rzi,rmi,rpi}.{s16,u16}.bf16` | Widen BF16 exactly, round and clamp to the destination's integer range | Eight exhaustive column digests in `gb10.json` |

Both signs and all payloads of NaN yield zero. Infinities clip to the
destination bounds. Directed rounding also applies to subnormals. This
slice validates the `h` / `h` operand constraints without extra modifiers.

CUDA 13.5.1, NVCC 13.5.79, `sm_121a`, GB10 gate 1438. The two native
assembler optimization levels agree on all 1,048,576 words per panel.
Changing nearest-even to toward-zero differs in 11,264 rows. Changing
unsigned BF16 rounding from down to up differs in 17,024 rows. Each
mutation changes one column. The tested BF16 `.sat` and `.ftz` forms are
rejected by NVCC and strict lowering.

CTest replays the normal and mutated panels. To reproduce the native panel,
build `convert.cu` with `nvcc -std=c++17 -arch=sm_121a` and run the binary
through the GB10 queue from an empty output directory. Repeat with
`-Xptxas=-O0` and with `-DMUTANT` for directories `low-out` and
`mutant-out`, using `normal-out` for the default build. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digest record. See [PTX ISA, cvt][cvt].

[cvt]: https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt
