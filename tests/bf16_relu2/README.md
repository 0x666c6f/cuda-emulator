# BF16 clamped ReLU² activation and store alignment

Manual standalone CPU fixture for the post-identity activation and epilogue
store paths of `prefill::the_activation_has_the_bits_of_the_general_function_for_every_bf16`.

## Pinned reference sources

Read-only Sparkplug consumer commit `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`:

| Path | Git blob SHA-1 | SHA-256 | Role |
| --- | --- | --- | --- |
| `crates/sparkplug-cuda/tests/prefill.rs` | `9cf141e3177866b541a87a9e66e688b3fde64b50` | `74e147767d78783c6d18113f6c89ee457a06386e6481c2b10ab1b2349dd9f8ef` | Lines 72-97 (`stored_as`) and 211-225 (`the_activation_has_the_bits_of_the_general_function_for_every_bf16`) |
| `crates/sparkplug-cuda/kernels/common.cuh` | `2c79fd93b7a66a3aaa7be7acba1f725ba1280df0` | `22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0` | Lines 20-30 (`bf16_to_f32`, `f32_to_bf16`, `round_bf16`), 44-48 (`clamped_relu2_bf16`), 62-116 (`ClampP`, `clamp_tanh`, `clamped_relu2_pair`) |
| `crates/sparkplug-cuda/kernels/k03_linear.cu` | `441a2327935480882d0f3b27c9c339bf4c58d337` | `7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6` | Lines 596-607, 849-895 (`gemm_put`), 909-948 (`gemm_store`), 1033-1061, 1180-1183 (`out.direct`) |
| `crates/sparkplug-core/src/numerics.rs` | `76b1395278de2bc6f32c9e09d8c9c18fe14c921a` | `ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253` | Lines 181-187 (`clamped_relu2_bf16`) |

## Run

From the standalone repository root on little-endian Linux with GNU C++17 and
Python 3.8 or newer:

```sh
nice -n 15 python3 -IB tests/bf16_relu2/check.py
```

Pass an optional read-only `SPARKPLUG_ROOT` argument to verify the consumer
commit, `tests/prefill.rs` Git blob and source SHA-256 digests before building:

```sh
nice -n 15 python3 -IB tests/bf16_relu2/check.py "$SPARKPLUG_ROOT"
```

No CMake registration, model weights, CUDA toolkit or GPU are needed.

## What is checked

- **Exhaustive 65,536-word BF16 sweep (`64 x 1024`)**: Every 16-bit word `v` in
  `0..=65535` is mapped to `0x0000` when `(v & 0x7F80) == 0x7F80` (the 512
  exponent-all-ones words) and kept as `v` otherwise, matching `prefill.rs`
  line 219 (`SHA-256 d5ba55fedffd424e7fcc8b6e3166fe8cfbb95b9e43083e5eab2ae2df64e39525`).
  Identity matrix multiplication is omitted; post-identity FP32 fragments feed
  `4` emulated blocks of `512` threads (`16` warps, `73,728` bytes of dynamic
  shared memory plus the emulator's `4,096`-byte shared guard).
- **Both alignment/dispatch store paths across all 11 clamps**: Execution starts
  with `clamp = 1.0` at byte offsets `before = 8` and `before = 4` for both
  guard fills `0xA5` and `0x5A`, then checks the remaining ten clamps
  `[0.5, 2.0, 4.0, 8.0, 10.0, 16.0, 32.0, 64.0, 128.0, 256.0]` at both `8` and
  `4` byte offsets with `0xA5`:
  - `before = 8` with a power-of-two clamp (`0.5..256.0`) takes `direct = true`:
    `ClampP` polynomial/exponential evaluation, BF16 RNE pair packing, warp XOR
    shuffles (`4` and `8`), `__byte_perm` (`0x5410` / `0x3276`) and 8-byte
    aligned `uint2` stores.
  - `before = 4` (4-byte aligned, off an 8-byte boundary) or `clamp = 10.0` (at
    both `8` and `4` offsets) takes `direct = false`: `72 x 256` shared-memory
    staging across `__syncthreads()`, dead-row filtering for rows `64..71`,
    general `clamped_relu2_bf16(round_bf16(v), clamp)` evaluation and 4-byte
    aligned `uint32_t` stores.
- **Independent pure-Python BF16 RNE oracle and guards**: Python computes all
  expected bytes from IEEE-754 binary32/BF16 round-to-nearest-even bit rules and
  `math.tanh`, cross-checked against frozen SHA-256 literals. Every launch must
  preserve the guarded input buffer, `128 + before` leading guard bytes, `4 + 128`
  trailing guard bytes, `fast == general` bit identity and `max == clamp * clamp`.
- **Frozen discriminating wrong-rounding control (`store-rtz`)**: At `clamp = 1.0`,
  replacing final BF16 RNE rounding `(b + 0x7FFFu + ((b >> 16) & 1u)) >> 16`
  with round-toward-zero truncation `b >> 16` must fail on both `before = 8` and
  `before = 4` with payload SHA-256
  `ff10204ab6fc3308211fdb7fc0f58e0d3f0e4d96e22d83ffd8ffa12450054482`, `3,806`
  differing words (`3,870` differing bytes), and first mismatch at word `7,681`
  (`0x1e01`, row `7`, col `513`), payload byte `15,362`, expected `0x01`
  (`0x0001`), observed `0x00` (`0x0000`), with all guards intact.

## NaN/zero policy and unsupported parts

- **Pre-mapped input policy (`prefill.rs` line 219)**: All 512 BF16 words with
  `(v & 0x7F80) == 0x7F80` (`+Inf`, `-Inf` and all 508 signaling/quiet BF16 NaNs)
  are mapped to `0x0000` (`+0.0`) before launch because an identity GEMM row
  containing `±Inf` or `NaN` multiplies off-diagonal `0.0` weights into `NaN`.
- **Direct special-value activation policy (`1 x 16` unmapped probe)**:
  - `+0.0` (`0x0000`), `-0.0` (`0x8000`), all negative finite BF16 values and
    `-Inf` (`0xFF80`) map to canonical `+0.0` (`0x0000`) on both paths.
  - All signaling and quiet positive/negative BF16 NaNs (`0x7F81..0x7FFF`,
    `0xFF81..0xFFFF`) map to `+0.0` (`0x0000`) on both paths via
    `fmaxf(NaN, 0.0f) == +0.0f`.
  - Raw `+Inf` (`0x7F80`) without pre-mapping saturates `tanh(+Inf) == 1.0` to
    `clamp * clamp` (`0x3F80` at `clamp = 1.0`), confirming why `prefill.rs`
    zeros exponent-all-ones inputs prior to the identity GEMM.
- **Unsupported parts and scope limits**:
  - Inline PTX instructions in `common.cuh` and `k03_linear.cu`
    (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`, `cvt.rn.bf16x2.f32` and
    `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) are unsupported in the
    standalone CPU emulator and fail closed via `emu/ptx_traps.h`. The direct CPU
    path substitutes IEEE-754 `exp2f`, `1.0f / (e + 1.0f)` and scalar BF16 RNE
    packing.
  - Omitted: BF16/INT4/MXFP8 GEMM accumulation, `k04_fp8.cu`, other epilogues
    (`NONE`, `ADD_BF16`, `F32`, `HALF`, `WHT64_HALF`), `CudaBackend` dispatch,
    Rust test harness execution, GPU hardware SFU/tensor-core execution and
    timing. Claims zero production coverage or hardware parity.
