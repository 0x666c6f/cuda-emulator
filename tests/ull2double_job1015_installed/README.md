# Installed uint64 to FP64 rounding replay

The fixture uses __ull2double_rn for inputs around 2^63, halfway ties,
and UINT64_MAX. It checks the halfway input that rounds to 2^64 and
the preceding integer that rounds to the binary64 predecessor. The
__ll2double_rn control must match its separate oracle and change
exactly 163 results.

The 229 little-endian pairs contain unsigned conversion first and
signed conversion second, as two binary64 words. GB10 gate 1015
captured 191 pairs using CUDA 13.5 for sm_121, --fmad=false and
--ftz=false. The earlier FP64 mode capture supplied 38 pairs.
The TSV stores input order and independent integer-derived expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for ull2double_job1015_installed.
The fixture installs and relocates both the package and its consumer.
