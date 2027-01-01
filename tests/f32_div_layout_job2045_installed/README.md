# GB10 explicit FP32 division under opposing operand load orders

Gate 2045 ran explicit `div.rn.f32` with CUDA 13.5 on GB10. One build loaded
the numerator first and the other loaded the denominator first. Both
binaries were run twice. All four captures match the same 576 words,
including 260 NaNs, 232 finite results and 84 infinities. The manifest pins
each binary, disassembly and output. The shared compressed TSV retains the
exact words for both layouts.

The installed replay uses the repository translator and the relocated
emulator library. A deliberately incorrect policy that quiets and propagates
the first NaN input changes 210 words while preserving their NaN class.
Flipping one result bit for the finite quotient 1/3 changes one word.

Build `capture.cu` with CUDA 13.5 and
`-arch=sm_121a -O3 --fmad=false --ftz=false --prec-div=true`, with and
without `-DDENOMINATOR_FIRST`. Pass a two-column file containing the raw
numerator and denominator words from the TSV and a result path.
