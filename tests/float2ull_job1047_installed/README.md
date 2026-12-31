# Installed FP32 to uint64 nearest-even replay

The fixture uses __float2ull_rn for both signed zeros, halfway ties,
inputs around 2^63, and the largest binary32 input below 2^64.
The __float2ll_rn control must match its separate oracle and change
exactly 118 results.

The 175 little-endian pairs contain unsigned conversion first and
signed conversion second, as two 64-bit integer words. GB10 gate 1047
captured 173 pairs using CUDA 13.5 for sm_121, --fmad=false and
--ftz=false. GB10 job 409 supplied the other two pairs. The TSV stores
input order and independent exact-rational expectations.

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, build
the three package libraries, and run CTest for float2ull_job1047_installed.
The fixture installs and relocates both the package and its consumer.
