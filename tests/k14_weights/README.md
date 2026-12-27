# K14 weights and bounded draws on CPU

From the emulator root, with GNU C++17 and Python 3.12 on Linux, pass a local
Sparkplug Git repository containing `daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
nice -n 15 python3 -IB tests/k14_weights/check.py "$SPARKPLUG" --mutate
nice -n 15 python3 -IB tests/k14_weights/check.py "$SPARKPLUG" --sanitize
```

The test reads eight pinned blobs into a temporary directory, verifies SHA-256,
and compiles the original `k14_sample.cu` with the Sparkplug adapter. No
checkout changes. No CUDA compiler, device, Cargo or network required.

## Compilation and runtime boundaries

The default adapter lacks the names enabled by these five switches. Define
`SPARKPLUG_EMU_ATOMIC_ADD_U32`, `SPARKPLUG_EMU_LONGLONG_AS_DOUBLE`,
`SPARKPLUG_EMU_ENABLE_DOUBLE_RN`, `SPARKPLUG_EMU_ENABLE_DDIV_RN` and
`SPARKPLUG_EMU_ENABLE_DSUB_RN` before including the adapter. Include
`fsub_rn.h` separately. The one remaining name at `sampler_math.cuh:14`
is `__noinline__`. The probe maps it to the GNU noinline attribute. Omitting
any one of the seven requirements must fail compilation at the missing name.

The two launchers use the adapter's synchronous CPU launch. The test supplies
scratch for one simulated SM and checks the library layout. It requires nearest
rounding, gradual FP32 input conversion, arithmetic right shift, no fast math
and no contraction. The existing inline PTX trap stays active. An unmapped
`cp_async4z` call and a nonfinite draft weight reaching the finite-only double
add must each abort with the expected message. Zero temperature must be refused
by the weights launcher with the output untouched.

## Exact comparisons

* `spk_m2_sample_weights` runs four batches, 208 binary64 results. Python
  rounds rational values to nearest even after each FP32 division and the
  subtraction, then after each binary64 operation in the fixed degree-13
  polynomial from `sparkplug-core/src/numerics.rs`. The floor is exact.
  For finite inputs between the cutoffs, k is in [-1075, 1024]. Both split
  powers of two are normal. The first scaling is exact and normal, so the
  oracle scales once and rounds at the final spacing, including subnormals.
  This checks the specified sequence, without assuming a correctly rounded
  mathematical exponential. Six pinned answers and both cutoffs with their
  neighbors exercise `exp64` directly. Subtracting before dividing changes
  85 weights with seed `0x140079`.
* `spk_k_sample_verify` runs SAMPLE only. The 36 calls check 70 tokens,
  flags, output guards and all other control bytes. Full equal logits at
  2,048 and 2,049 entries test clearing and setting overflow. Screened
  rows retain the existing overflow flag. Invalid min_p adds a numeric
  fault. Eleven seed/position pairs exercise plain draws, zero-total draft
  fallback after 0/0 and one-hot drafts against a uniform target. For a
  rejection the two remaining tokens each have half the residual mass.
  The Python counter generator is checked against the zero-vector answer.
* Only the two negative controls under `--mutate` change temporary copies.
  Dropping the low ln(2) term must produce the predicted wrong exponential.
  Reusing the acceptance stream for the residual changes token 5 to 9 at
  seed 3, position 2. A crash never counts as finding either fault.

These cases exclude VERIFY bookkeeping, general weighted sampling, top-k
and top-p truncation, multi-SM execution, GPU parity and production coverage.
