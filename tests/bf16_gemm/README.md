# Tiled BF16 matrix product

Build the `bf16_gemm` target with tests enabled, then run
`ctest --test-dir build -V -R '^bf16_gemm_values$'`.

Six blocks, each with two warps, compute a 35 by 29 result from 37 features.
The mathematical operation is C + A times the transpose of B. Each block
packs both inputs from FP32. Both warps fill one shared tile of A, then
load it with `ldmatrix_x4`. Each warp supplies its own eight columns of B.
All lanes issue `mma_gb10::bf16` three times, carrying four FP32 values.
Only active output elements are stored, including the low half of the
last pair. Nonzero input padding and output guards expose mask errors.

The Python reference uses integer dot products and rounds the magnitude of
each result directly to eight significant bits with ties to even. Every
input and partial sum is exact in its intended format. This isolates layout,
accumulator carry and store errors. It cannot determine a device reduction
rule or establish hardware parity.

The test compares both packed inputs, all three FP32 prefix matrices and
the entire guarded BF16 allocation on three schedules. It then injects eight
faults into the kernel. Each fault reports differing element counts in that
order, splitting the final allocation into live and guard counts. Reversing
both input pairs leaves every dot product unchanged, so checking only the
final store would miss that fault.
