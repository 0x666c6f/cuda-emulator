# BF16 clamped ReLU² activation and store alignment

Manual standalone CPU fixture for a clamped ReLU² activation behind a matrix product and its two
store paths. The fast path, which takes aligned outputs, must have the bits of the general function for
every BF16 value.

## Run

From the standalone repository root on little-endian Linux with GNU C++17 and
Python 3.8 or newer:

```sh
nice -n 15 python3 -IB tests/bf16_relu2/check.py
```

No CMake registration, model weights, CUDA toolkit or GPU are needed.

## What is checked

- **Exhaustive 65,536-word BF16 sweep (`64 x 1024`)**: Every 16-bit word `v` in
  `0..=65535` is mapped to `0x0000` when `(v & 0x7F80) == 0x7F80` (the 512
  exponent-all-ones words) and kept as `v` otherwise (`SHA-256 d5ba55fedffd424e7fcc8b6e3166fe8cfbb95b9e43083e5eab2ae2df64e39525`).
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

- **Pre-mapped input policy**: All 512 BF16 words with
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
    `clamp * clamp` (`0x3F80` at `clamp = 1.0`), which is why
    exponent-all-ones inputs are zeroed before the sweep.
- **Unsupported parts and scope limits**:
  - The inline PTX that a device kernel would use here
    (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`, `cvt.rn.bf16x2.f32` and
    `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) is unsupported in the
    CPU emulator and stops via `emu/ptx_traps.h`. The direct CPU
    path substitutes IEEE-754 `exp2f`, `1.0f / (e + 1.0f)` and scalar BF16 RNE
    packing.
  - Omitted: the matrix product itself, other epilogues, execution on GPU
    hardware and timing.
