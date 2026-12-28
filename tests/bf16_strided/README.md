# BF16 submatrix product

Build the bf16_strided target and run ctest -R '^bf16_strided_values$' -V.
Each of two sets of five parent buffers contains the same logical A, B and C
at different row and column offsets. Both FP32 and BF16 destinations have
their own pitches and offsets. All pitches are in elements. B is K by N,
so its adjacent K elements are one leading dimension apart.

Four two-warp blocks compute C + A times B for M=23, N=19 and K=27. Every
warp participates in two BF16 matrix instructions, including masked lanes.
CPU inputs are checked for writes. The scalar integer reference works on
dense logical rows before embedding. An independent scalar FP32 calculation
rounds after every step and must agree. The test checks every destination byte,
including 1,611 untouched elements in each output allocation.

For each layout the test predicts the full bytes of using N as the B pitch
and of swapping B's row and column indices at the correct pitch. Both must
differ from the correct FP32 result and each other. It also checks loss of
the B offset and incorrect pitches of A, C and either destination. All seven
faults must match their own predicted bytes. The witness lists row, column,
correct result, tight B and transposed B in units of 1/128. Each
fault count lists changed FP32 values, FP32 padding, BF16 values and BF16
padding, in that order. This fixture establishes CPU layout behavior only.
