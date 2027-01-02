# Installed uint32 to FP64 replay

This fixture uses __uint2double_rn for zero, UINT32_MAX and values
straddling 2^31. An integer-only oracle supplies the exact binary64
result words. Substitution with __int2double_rn must change all 74
inputs with bit 31 set and match the separate signed oracle.

The 144 pairs of little-endian 64-bit results contain signed conversion
first and unsigned conversion second. Gate 985 captured 119 pairs on
GB10 with CUDA 13.5 for sm_121, --fmad=false and --ftz=false.
The other 25 pairs come from gate 972 and the GB10 FP64 mode capture.
The TSV stores the same input order, with the unsigned expectation first.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for uint2double_job985_installed.
The fixture installs and relocates both the package and its consumer.
