# Installed signed int32 to FP64 replay

This fixture uses __int2double_rn for zero, both int32 endpoints,
neighbors of powers of two, and interior integers. The unsigned
substitution calls __uint2double_rn with the same input bits and
must change all 152 negative inputs.

The 306 pairs of little-endian 64-bit results contain signed conversion
first and unsigned conversion second. Gate 972 captured 241 pairs on
GB10 with CUDA 13.5 for sm_121, --fmad=false and --ftz=false. The other
65 pairs come from the retained GB10 FP64 mode capture. The TSV stores
the input order and independent bit-constructed expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for int2double_job972_installed.
The fixture installs and relocates both the package and its consumer.
