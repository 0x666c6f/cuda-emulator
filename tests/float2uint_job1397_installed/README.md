# Installed FP32 to uint32 negative fractional conversions around −1

GB10 job 1397 captured five input rows. Seven retained rows were authenticated
against the generic-source and rounding-suite GB10 column digests. Each row
holds four little-endian uint32 results, in round-down, round-up, nearest-even
and toward-zero order.

Negative fractions around −1 convert to zero in all four rounding modes.
The sign controls include both signed zeros and FP32 values on either side
of +1. All 48 raw words must match the capture and exact rational reference.
Substituting signed conversion changes eight round-down, four round-up,
eight nearest-even and four toward-zero results.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1397_installed$'` from the build directory.
