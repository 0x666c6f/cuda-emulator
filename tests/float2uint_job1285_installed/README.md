# Installed FP32 to uint32 directed rounding at the positive subnormal boundary

GB10 job 1285 captured three pairs. Seven retained pairs were authenticated
against the generic-source and rounding-suite GB10 column digests. Each
pair contains two little-endian 32-bit words, round-down first and round-up second.

The replay checks both signed zeros, positive subnormals, their first two
normal neighbors, and the largest binary32 below 2^32. All 20 words must
match the capture and exact rational reference. Replacing subnormals with
same-sign zeros changes five round-up results and zero round-down results.
The first normal remains exactly zero down and one up in both passes.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1285_installed$'` from the build directory.
