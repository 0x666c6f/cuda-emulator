# FP4 expansion with separate lane scales

| Native instruction | Emulator operation | GB10 evidence |
|---|---|---|
| `cvt.rn[.relu][.satfinite].scaled::n2::ue8m0.bf16x2.e2m1x2` | Unpack two E2M1 nibbles, apply the corresponding UE8M0 scale to each lane, round to BF16, and apply the requested ReLU and finite saturation behavior | Four exhaustive per-lane scale digests |

GB10 gate 1566, CUDA 13.5.1, sm_121a. Each form tests all 256 packed
bytes against all 256 scale-byte values in each lane. The two scale bytes
vary independently of the packed nibble values and can differ within a
row. The low nibble uses the low scale byte. Scale byte 255 returns
canonical BF16 NaN, including on zero and with ReLU enabled.

Native optimizer settings agree on all 262,144 output words per panel.
Swapping the scale bytes changes 64,264 rows. Removing ReLU from the
saturated form changes 49,024 rows. Each mutation changes one column.
NVCC and strict lowering reject the tested alternate rounding and scale
type spellings.

Build `convert.cu` with `nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a`
and run the binary through gpuq from `normal-out`. Repeat with
`-Xptxas=-O0` and `-DMUTANT` for `low-out` and `mutant-out`. Run
`python3 -B freeze.py <capture-directory>` to check the independent oracle
and emit the digests. CTest replays those digests.

[PTX ISA conversion and lane scale operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
