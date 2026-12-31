# Installed FP64 to int32 directed rounding

GB10 job 1152 captured floor and ceiling for 18 inputs at six signed halfway
values and their immediate neighbors. Job 695 supplied four pairs for the
signed zeros and int32 endpoints. Each pair is stored as two little-endian
32-bit words. The replay compares both modes with the capture and exact
rational references. Swapping the two modes must cause 18 mismatches per mode.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2int_job1152_installed$'` from the build directory.
