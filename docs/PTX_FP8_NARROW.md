# FP16 pairs narrowed to FP8

The inline translator maps the four native
`cvt.rn.satfinite{.relu}.{e4m3x2,e5m2x2}.f16x2` forms through the packed
binary16 narrowing helpers. Each half word rounds to nearest even and
feeds the corresponding byte. Overflow and infinities saturate to the
destination's signed maximum finite value. Both signs of input NaN
produce the positive canonical FP8 code `0x7f`. With ReLU, negative
results including negative zero become positive zero independently in
each lane.

The [fixture](../tests/ptx_fp8_narrow/narrow.cu) visits all 65,536
binary16 words in each lane. The low lane uses the row index and the high
lane uses an odd affine permutation. This checks every scalar bit pattern
in both lane positions and does not enumerate every possible pair. In
particular, the sweep includes both signs of zero, every subnormal,
rounding boundaries, saturation, infinities and all NaN payloads.

NVCC 13.5.79 on GB10 accepted the four forms above. It rejected the
`.rz` and BF16-input variants tested by the fixture, and strict
translation rejects them too. For the valid mutation, deleting ReLU
from one E4M3 conversion must make that result column equal to plain
E4M3 narrowing with all other columns equal. Native and emulator replay
both enforce the comparison.

Run `ctest --test-dir build -R '^inline_ptx_fp8_narrow$' --output-on-failure`
to compare complete panels and the [per-form digests](../tests/ptx_fp8_narrow/gb10.json).
Native captures use `nvcc -std=c++17 -O3 -arch=sm_121a` with the fixture
source, optionally adding `-Xptxas=-O0` for the layout control or
`-DMUTANT` for the single-column change. The program writes
`pairs.bin` with four independent words per input row.

[PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
