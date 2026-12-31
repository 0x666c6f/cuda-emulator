# Installed FP32 to int64 directed rounding at the subnormal boundary

GB10 job 1251 captured six pairs. Twelve retained pairs were authenticated
against the generic-source and rounding-suite GB10 column digests. Each
little-endian pair stores two 64-bit words, round-down first and round-up second.

The replay checks both signed zeros, both signs of the smallest and largest
subnormals, and their neighboring inputs. It also checks the largest binary32
integer below 2^63 and the exact −2^63. All 36 words must match the capture
and exact rational reference. Replacing subnormals with same-sign zeros
changes five words per mode.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2ll_job1251_installed$'` from the build directory.
