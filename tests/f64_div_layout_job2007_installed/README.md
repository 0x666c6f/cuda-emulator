# GB10 explicit FP64 division under two operand load layouts

Gate 2007 ran explicit `div.rn.f64` with CUDA 13.5 on GB10. The direct build
loaded the denominator first. The volatile build loaded the numerator first.
Each binary was run twice. All four captures match the same 576 words,
including 260 NaNs, 232 finite results and 84 infinities. The manifest pins
each binary, disassembly and output. The shared compressed TSV retains the
exact words for both layouts.

The installed replay uses the repository translator and the relocated
emulator library. Swapping the two NaN inputs changes 30 words. Flipping
one result bit for the finite quotient 1/3 changes one word.

Build `capture.cu` with CUDA 13.5 and
`-arch=sm_121a -O3 --fmad=false --ftz=false --prec-div=true`, with and
without `-DVOLATILE_LAYOUT`. Pass a two-column file containing the raw
numerator and denominator words from the TSV and a result path.
