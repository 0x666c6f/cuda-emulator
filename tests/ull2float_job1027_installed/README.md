# Installed uint64 to FP32 rounding replay

The fixture uses __ull2float_rn for inputs around 2^63, halfway ties,
and UINT64_MAX. It checks the halfway input that rounds to 2^64 and
the immediately adjacent integers. The __ll2float_rn control must
match its separate oracle and change exactly 154 results.

The 206 little-endian pairs contain unsigned conversion first and
signed conversion second, as two binary32 words. GB10 gate 1027
captured 191 pairs using CUDA 13.5 for sm_121, --fmad=false and
--ftz=false. GB10 job 409 supplied the other 15 pairs. The TSV stores
input order and independent integer-derived expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for ull2float_job1027_installed.
The fixture installs and relocates both the package and its consumer.
