# Installed FP32 to uint64 directed rounding at the subnormal boundary

GB10 job 1235 captured three pairs. Seven pairs were authenticated against
the retained generic source and rounding suite GB10 column digests. Each
little-endian 64-bit pair stores round-down first and round-up second.

The replay checks both signed zeros, positive subnormals, and their adjacent
normals. It also checks the largest binary32 integer below 2^64, whose result
is 0xffffff0000000000 in both modes. All 20 words must match the capture and
exact rational references. Replacing subnormals with zero changes five
round-up words and zero round-down words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2ull_job1235_installed$'` from the build directory.
