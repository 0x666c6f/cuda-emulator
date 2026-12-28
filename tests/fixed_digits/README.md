# Fixed-point activation staging at exponent-range boundaries

Manual standalone CPU fixture. A kernel for an integer matrix product turns each group of BF16
activations into fixed point with one exponent. The digits must hold at the edges of the exponent range.

## Run

From the standalone repository root on little-endian Linux with GNU C++17 and
Python 3.8 or newer:

```sh
nice -n 15 python3 -IB tests/fixed_digits/check.py
```

No CMake registration, model weights, CUDA toolkit or GPU are needed.

## What is checked

- **Staging on the CPU fiber emulator**: `stage.cpp` has `fixed_digits` and
  `digit_pair` in a 24-warp (`768`-thread) group staging loop on `emu::run_grid`,
  exercising warp `mx` / `emax` XOR-shuffle reductions, `bst[G * 64]` balanced
  `s4` nibble packing (with zero nibbles in k-slots `2, 3, 6, 7`), biased 16-bit
  warp reductions into `sd[G * 4]`, split exponent factors `fe[G * 2]`,
  per-column `digit_pair(u, 0..3)` outputs and `(int8_t)((u ^ 0x08080808u) >> 8t) == digit_pair(u, t) + 8`.
- **All 8 linear rows (`K = 1536`, `G = 48`)**:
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
- **Predeclared wrong-rounding negative controls**:
  - `trunc-shift` (`v >> sh` truncation on `45_binades`): `415`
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

- The integer `mma` that would read these digits is inline PTX, which the CPU
  emulator does not have (`emu/ptx_traps.h`), and is outside this fixture.
- Omitted: tile loads, zero-point and scale handling, dot products, the FP32
  accumulation of the groups, stores, CTest registration, a GPU and timing.
