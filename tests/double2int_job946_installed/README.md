# Installed FP64 to signed int32 rounding replay

Spark A GB10 gate 946 used CUDA 13.5 for sm_121 with --fmad=false and
--ftz=false. Its capture contains 261 little-endian pairs of 32-bit
results in input order, first round-down and then nearest-even.
The TSV stores the same inputs and independent exact-rational
expectations. Both routes cover signed zeros, int32 endpoints,
halfway ties and adjacent inputs. Replacing round-down with nearest-even
must change exactly 128 results.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for double2int_job946_installed.
The fixture installs and relocates both the package and its consumer.
