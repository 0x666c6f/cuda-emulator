# GB10 explicit FP32 addition under opposing operand load orders

Gate 2065 ran explicit `add.rn.f32` with CUDA 13.5 on GB10. One build loaded
the left operand first and the other loaded the right operand first. Both
binaries were run twice. All four captures match the same 576 words,
including 254 NaNs, 254 finite results and 68 infinities. The manifest pins
each binary, disassembly and output. The shared compressed TSV retains the
exact words for both layouts.

The installed replay uses the repository translator and the relocated
emulator library. A deliberately incorrect policy that quiets and propagates
the first NaN input changes 210 words while preserving their NaN class.
Flipping one result bit for the finite sum 1 + 3 changes one word.

Build `capture.cu` with CUDA 13.5 and
`-arch=sm_121a -O3 --fmad=false --ftz=false --prec-div=true`, with and
without `-DRIGHT_FIRST`. Pass a two-column file containing the raw
left and right operand words from the TSV and a result path.
