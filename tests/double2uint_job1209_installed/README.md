# Installed FP64 to uint32 directed rounding at the subnormal boundary

GB10 job 1209 supplied six missing words. Job 695 and the earlier FP64-mode
capture supplied five complete pairs. Job 958 supplied two round-up words.
Each little-endian 32-bit pair stores round-down first and round-up second.

The replay checks both signed zeros, positive subnormals, and their adjacent
normals. It compares all 18 words with the capture and exact rational
references. Replacing subnormals with zero changes five round-up words and
zero round-down words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2uint_job1209_installed$'` from the build directory.
