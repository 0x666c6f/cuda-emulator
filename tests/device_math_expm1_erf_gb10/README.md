# CUDA 13.5 `expm1f` and `erff` GB10 replay

`cuda_emu_expm1f` and `cuda_emu_erff` select the existing CUDA 13.5 instruction-sequence templates, `Device<FTZ>::expm1<13050>` and `Device<FTZ>::erf<13050>`. Those templates and their operation order are the sequences merged with #289 and #317; this fixture does not replace them with host library approximations. The unsuffixed float overloads and the double overloads keep their previous paths.

`sweep.in` contains 65,536 pairs of little-endian float words. The probe uses the first word of each pair. `sweep.gb10` contains 29 little-endian result words per input row; column 14 is `expm1f` and column 20 is `erff` (both zero-based). Every one of the 65,536 results for each function is compared as a raw word.

- `device_math_expm1_erf_gb10_replay` builds `probe.cpp` with `-O3 -DNDEBUG -ffp-contract=off` and requires zero mismatches.
- `device_math_expm1_erf_gb10_faults` repeats the replay with a copied header whose selected CUDA 13.5 return expression XORs the result word's low bit for one function at a time. Each one-ulp mutation must be rejected in its own column while the other column stays at zero, so the comparator cannot accept a one-bit error.
- `device_math_expm1_erf_gb10_installed` installs and relocates the package, then repeats the Release replay using only the relocated headers.

The frozen files have SHA-256 `d967728a1ef1dd246a31a23f30960f31cfb5893fb579f82b2e0bb9c97645dad8` (`sweep.in`) and `004a35a391ee479ab6224f97b9de652fb22dbcffa7e4d20cb63f5106d0d215c0` (`sweep.gb10`).
