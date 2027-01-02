# Installed FP64 to int32 directed rounding at the subnormal boundary

GB10 job 1197 supplied eight input pairs. Job 695 and the earlier FP64-mode
capture supplied four retained pairs each. In every little-endian pair of
32-bit words, round-down comes first and round-up comes second.

The replay checks both signed zeros, small and large subnormals, and their
adjacent normals. It compares all 32 words with the capture and exact rational
references. Replacing subnormals with same-sign zeros must cause exactly five
differences per rounding mode.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2int_job1197_installed$'` from the build directory.
