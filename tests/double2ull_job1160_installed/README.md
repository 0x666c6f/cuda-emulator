# Installed FP64 to uint64 directed rounding

GB10 job 1160 captured floor and ceiling for 18 inputs at six positive halfway
values and their immediate neighbors. Job 695 supplied five pairs, including
the largest binary64 value below 2^64. Each pair is two little-endian 64-bit
words. The replay compares both modes with the capture and exact rational
references. Swapping the two modes must cause 19 mismatches per mode.

At 4503599627370367.5, the two modes return 4503599627370367 and
4503599627370368. Both agree on its adjacent representable integers.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2ull_job1160_installed$'` from the build directory.
