# Installed FP32 to uint32 directed rounding around 257.25

GB10 job 1333 captured eight pairs. Four retained pairs were authenticated
against the generic-source and rounding-suite GB10 column digests. Each
pair contains two little-endian 32-bit words, round-down first and round-up second.

At 257.25 and its two immediate binary32 neighbors, round-down returns 257
and round-up returns 258. All 24 raw outputs must match the capture and exact
rational reference. Swapping directions changes seven outputs per mode.
Substituting signed conversion changes one per mode, at 2^31.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1333_installed$'` from the build directory.
