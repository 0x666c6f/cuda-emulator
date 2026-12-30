# Relocated Free Scalar FP8 NaN Canonicalization & Signed-Zero Check

`small_float_nan_conversions_installed` installs `cuda-emulator` into a
disposable prefix, relocates it to a fresh directory, builds a standalone
consumer via `find_package(cuda_emulator CONFIG REQUIRED)`, and verifies exact
raw words for the free scalar FP8 conversion functions (`__nv_cvt_float_to_fp8`,
`__nv_cvt_double_to_fp8`, `__nv_cvt_halfraw_to_fp8`,
`__nv_cvt_bfloat16raw_to_fp8`, `__nv_cvt_fp8_to_halfraw`, and
`__nv_cvt_fp8_to_bf16raw`) across `__NV_E4M3`/`__NV_E5M2` and
`__NV_NOSAT`/`__NV_SATFINITE`:

- Matches all 712 exact raw output words against CUDA 13.5.79 (`golden.json`),
  covering signed zeros (`+0.0`/`-0.0`), subnormal underflow to signed zero,
  `+/-inf`, qNaN/sNaN/negative/payload NaN canonicalization, and exhaustive
  256-code widening to `__half_raw` and `__nv_bfloat16_raw` in Debug and Release.
- Rejects both a wrong-NaN-canonicalization control (preserving sign on
  non-double NaNs) and a lost-zero-sign control (`-0.0` collapsing to `+0.0`)
  on the disposable relocated installation.
