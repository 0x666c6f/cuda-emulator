# Installed FP64 to uint32 directed rounding

GB10 job 1184 captured floor and ceiling for 18 inputs at six positive halfway
values and their immediate neighbors. Job 695 supplied five pairs, including
the maximum unsigned 32-bit integer. Each pair is two little-endian 32-bit words.
The replay compares both modes with the capture and exact rational references.
Swapping the two modes must cause 21 mismatches per mode.

At 4294967264.5, the two modes return 4294967264 and 4294967265. Each
neighbor gives the same respective pair.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2uint_job1184_installed$'` from the build directory.
