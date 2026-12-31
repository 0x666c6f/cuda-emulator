# Installed FP32 to uint32 directed rounding at the upper limit

GB10 job 1316 captured five pairs. Four retained pairs were authenticated
against the rounding-suite GB10 column digests. Each pair contains two
little-endian 32-bit words, round-down first and round-up second.

The largest FP32 below 2^32 converts to 0xffffff00. The exact 2^32 and its
three successors saturate to 0xffffffff. Both rounding directions must
match all 18 raw outputs from the capture and exact rational reference.
Substituting signed conversion changes eight outputs per mode while the
largest FP32 below 2^31 stays exact.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1316_installed$'` from the build directory.
