# K03 fixed-point activation staging at exponent-range boundaries

Manual standalone CPU fixture for the group fixed-point activation staging subset of
`linear::fixed_point_staging_holds_at_the_edges_of_the_exponent_range`.

## Pinned reference sources

Read-only Sparkplug consumer commit `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`
(tree `87f1518fa411f0170a2ec5d301c56be7af2359c8`):

| Path | Git blob SHA-1 | SHA-256 | Role |
| --- | --- | --- | --- |
| `crates/sparkplug-cuda/tests/linear.rs` | `00c12adb82a71746176c5f15bbcde93af59c78c1` | `8e3ef3afafc1ee793f6ffa9f11afdecb544e7afee982e8c44e9db5eb2b92f444` | Lines 23-25 (`noise`) and 161-194 (`fixed_point_staging_holds_at_the_edges_of_the_exponent_range`) |
| `crates/sparkplug-cuda/kernels/k03_linear.cuh` | `67de43c378a9be68f9a0ea90c057b5bc1ace1480` | `b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef` | Lines 188-201 (`fixed_digits`, `digit_pair`) and 203 (`kU4Warps = 24`) |
| `crates/sparkplug-cuda/kernels/k03_linear.cu` | `441a2327935480882d0f3b27c9c339bf4c58d337` | `7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6` | Lines 241-273 (`k_linear_u4` 32-column group staging) and 447 (`u ^ 0x08080808u` window byte view) |
| `crates/sparkplug-core/src/numerics.rs` | `76b1395278de2bc6f32c9e09d8c9c18fe14c921a` | `ea9d2de896e747b8790d1320f75f32ddd11684e8a0cade072dc69a148af9f253` | Lines 11-19 (`f32_to_bf16`) and 259-261 (`f32_to_bf16_bytes`) |

## Run

From the standalone repository root on little-endian Linux with GNU C++17 and
Python 3.8 or newer:

```sh
nice -n 15 python3 -IB tests/fixed_digits/check.py
```

Pass an optional read-only `SPARKPLUG_ROOT` argument to verify the consumer
commit, `tests/linear.rs` Git blob, source SHA-256 digests and verbatim
character identity of `fixed_digits` and `digit_pair` against `k03_linear.cuh`:

```sh
nice -n 15 python3 -IB tests/fixed_digits/check.py "$SPARKPLUG_ROOT"
```

No CMake registration, model weights, CUDA toolkit or GPU are needed.

## What is checked

- **Exact production staging bodies on the CPU fiber emulator**: `stage.cpp`
  embeds the verbatim `fixed_digits` and `digit_pair` bodies from
  `k03_linear.cuh` lines 188-201 inside `k_linear_u4`'s 24-warp (`768`-thread)
  group staging loop (`k03_linear.cu` lines 241-273) on `emu::run_grid`,
  exercising warp `mx` / `emax` XOR-shuffle reductions, `bst[G * 64]` balanced
  `s4` nibble packing (with zero nibbles in k-slots `2, 3, 6, 7`), biased 16-bit
  warp reductions into `sd[G * 4]`, split exponent factors `fe[G * 2]`,
  per-column `digit_pair(u, 0..3)` outputs and `(int8_t)((u ^ 0x08080808u) >> 8t) == digit_pair(u, t) + 8`.
- **All 8 pinned `linear.rs` rows (`K = 1536`, `G = 48`)**:
  `2^-100` (`scaled(7.9e-31)`), `2^+100` (`scaled(1.3e30)`), `subnormal`
  (`scaled(1.0e-39)`), `45_binades` (`wide` with `wide[7] = 3.0e4`), `zeros`
  (`+0.0`), and single-element `NaN`, `+Inf` and `-Inf` injections at `k / 2 = 768`
  (group `24`, where `(mx >> 7) == 255` sets `fe[48]` to canonical quiet NaN
  `0x7FC00000` while keeping the other `47` groups intact). `2^-100` and
  `45_binades` run under both `0xA5` and `0x5A` guard fills.
- **16-group boundary row (`edge_groups`, `K = 512`, `G = 16`) and multi-iteration
  row (`multi_iter_4096`, `K = 4096`, `G = 128`)**:
  Covers pure subnormals and `+-0.0` (`emax = 1`), the `e = 0` / `e = 1` seam,
  extreme finite group scale `emax = 254`, low-exponent `sh = 30` 1-ULP
  normal-vs-subnormal threshold (`emax = 31`: `0x0080` `+-0.5 -> +-1` vs
  `0x007F` `+-127/256 -> 0`), `sh = 30` vs `sh = 31` flush boundary (`emax = 32`
  and `emax = 127`), extreme shifts `sh = 32..253` without 32-bit shift
  wraparound, `digit_pair` saturation at `-136` and `+119`, odd/even split
  exponents around `emax = 155, 156, 157`, all `-0.0` (`0x8000`), and `+Inf`,
  `-Inf`, signaling `0x7F81` and negative `0xFFFF` NaN group poison, plus
  multi-iteration warp staging (`8 * G = 1024 > 768`).
- **Independent pure-Python `Fraction` + Euclidean radix-16 oracle**: Expected
  values are derived from exact rational BF16 values `x * 2^(156 - emax)`,
  rational round-half-away-from-zero `floor(|q| + 1/2)` and centered modulo-16
  Euclidean division (without `<< 22`, `sh >= 31` special-casing or `0x88888888`
  XOR), asserting `|xi * 2^(emax - 156) - x| <= 0.5 * 2^(emax - 156)` (and `== 0`
  for `sh <= 22`).
- **Predeclared wrong-rounding negative controls (`k03_linear.cuh:193`)**:
  - `trunc-shift` (`v >> sh` truncation on `linear.rs` `45_binades`): `415`
    differing bytes, first mismatch at payload byte `0` (`bst[w=0,g=0,S=0,d=0,tt=0]`,
    expected `0x30`, observed `0x20`).
  - `trunc-shift` on `edge_groups`: `110` differing bytes, first mismatch at
    payload byte `514` (`bst[w=128,g=2,S=4,d=0,tt=0]`, `sh = 24` non-tie `+-32.75`,
    expected `0xf1`, observed `0x00`).
  - `rne-tie` (ties-to-even instead of ties-away-from-zero on `edge_groups`):
    `63` differing bytes, first mismatch at payload byte `518`
    (`bst[w=129,g=2,S=4,d=0,tt=1]`, `sh = 23` exact tie `+-64.5`, expected `0xf1`,
    observed `0x00`).
  - `shift30-zero` (`sh >= 30u ? 0u` off-by-one cutoff on `edge_groups`): `52`
    differing bytes, first mismatch at payload byte `644`
    (`bst[w=161,g=2,S=5,d=0,tt=1]`, `sh = 30` tie `+-0.5`, expected `0xf1`,
    observed `0x00`).

## Unsupported parts and scope limits

- Inline PTX instructions in `k03_linear.cu` (`mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32`,
  `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, `ld.global.nc.L1::evict_first.L2::256B`,
  `prefetch.global.L2` and `griddepcontrol.*`) are unsupported by the standalone
  CPU emulator (`emu/ptx_traps.h`) and are outside this staging-only fixture.
- Omitted: INT4 tile loads, zero-point/scale unpack, `mma_m16n8k64_u4s4` /
  `mma_m16n8k32_u8s8` tensor-core dot products, FP32 `fmaf` group accumulation,
  epilogue stores, `k03_batch.cu` multi-slot execution, `CudaBackend` / Rust
  libtest execution, CMake/CTest registration, physical GPU parity and timing.
  Claims zero production coverage or hardware parity (`0/190`).
