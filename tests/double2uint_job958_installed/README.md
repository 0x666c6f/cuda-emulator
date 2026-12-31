# Installed FP64 to uint32 rounding replay

Spark A GB10 gate 958 used CUDA 13.5 for sm_121 with --fmad=false and
--ftz=false. Its capture contains 206 little-endian pairs of 32-bit
results in input order, first upward rounding and then nearest-even.
The TSV stores the same inputs and independent exact-rational
expectations. Both routes cover signed zeros, UINT32_MAX, halfway
ties and adjacent inputs. Replacing upward rounding with nearest-even
must change exactly 101 results.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for double2uint_job958_installed.
The fixture installs and relocates both the package and its consumer.
