# Installed signed int64 to FP64 rounding replay

The fixture uses __ll2double_rn for zero, both signed int64 endpoints,
and integers around halfway ties near 2^53 and at larger magnitudes.
Substituting __ll2double_rz must match its separate oracle and change
exactly 236 results.

The 577 little-endian pairs contain nearest-even first and toward-zero
second, as two binary64 words. GB10 gate 1000 captured 539 pairs using
CUDA 13.5 for sm_121, --fmad=false and --ftz=false. The earlier FP64
mode capture supplied 38 pairs. The TSV stores the same input order
and independent integer-derived expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for ll2double_job1000_installed.
The fixture installs and relocates both the package and its consumer.
