# GB10 FP64 add operand layouts and NaN results

Gate 1972 ran the same ordered inputs with two CUDA 13.5 binaries. Both use
`add.rn.f64`. The `VOLATILE_LAYOUT` build and the direct-load build differ on
30 additions with two distinct NaN words after quieting. The other 2,274
results match, including all finite controls. Each binary was captured twice.

The fixture checks the 2,304 words of each pinned capture against a relocated
installation. For 30 conflicts it uses the operand order measured for the
specific native layout in the test witness. It separately executes each pair
through the unmodified translator path and verifies the named abort. For the
other 2,274 inputs per layout it checks production inline PTX directly.
The wrong-layout, FP64-NaN canonicalization, and finite bit-flip controls
must differ in 30, 430, and one result respectively.

The frozen captures are compressed TSV files. The verifier checks the
uncompressed hashes and refuses data from any other capture. The volatile
layout reproduces the original non-inlined words from gates 1945 and 1947.

CUDA 13.5 reproduces the two captures from `capture.cu` on GB10 with
`-arch=sm_121a -O3 --fmad=false --ftz=false --prec-div=true`, with and
without `-DVOLATILE_LAYOUT`. The source SHA-256 is
`f366723a60ee5641021b0cb4c4b2e99c3c1660e1fbf5b916c4debb361b2c64bd`.
