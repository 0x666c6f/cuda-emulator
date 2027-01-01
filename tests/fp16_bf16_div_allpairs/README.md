# `__hdiv` and `__h2div` of `__half` and `__nv_bfloat16` over all ordered pairs

CUDA 13.5 divides `__half` and `__nv_bfloat16` through an FP32 reciprocal (`rcp.approx.ftz.f32`) and a correction, so the GB10's quotient is not settled by IEEE rounding alone. `allpairs.cu` is unchanged CUDA source: for each first word `a` it computes `__hdiv(a, b)` for every `b` of 0 .. 65535, and `__h2div` with `(a, b)` in its low lane and `(P(a), Q(b))` in its high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once. For each of the 6 results and each `a` it writes the SHA-256 of the 65,536 result words.

On a GB10 (nvcc 13.5, `-arch=sm_121`, gpuq gate job 2810, all rows twice with identical bytes) these are the row digests; `gb10.txt` holds, for each result, the SHA-256 of the row digests of the CTest rows, of 4 control rows, and of all 65,536 rows. The emulator's answers equal the GB10's for all 4,294,967,296 pairs of each of the 6 results (see `evidence.json`, which gives for each result its capture digest next to the controls refused against that capture). Only row digests are kept: each row is hashed as soon as it is computed (256 rows at a time), on the GB10 and here; no matrix of all results is written.

| Test | Holds |
| --- | --- |
| `fp16_bf16_div_allpairs` | 4,333 rows equal GB10 for all 6 results: every `a` whose `__half` or `__nv_bfloat16` exponent field is all zeros or all ones (zeros, subnormals, infinities, NaN), `0x3C00`, and 256 rows from a fixed seed. Refused: one result bit changed in row `0x3C00` of each of the 6 results (`FAULT_FLIP`), and the lanes of `__h2div` exchanged (`FAULT_SWAP`) |
| `fp16_bf16_div_allpairs_installed` | the same, with the headers of the build's package, installed and then moved |

The full sweep is opt-in, about 10 minutes on 20 cores:

    python3 -IB tests/fp16_bf16_div_allpairs/check.py full g++
