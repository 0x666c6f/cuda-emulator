# Installed FP32 to uint32 nearest-even rounding at 513.5 and 514.5

GB10 job 1350 captured nine words. Two retained anchors were authenticated
against the rounding-suite GB10 column digest. Each word is a little-endian
uint32 nearest-even result.

Both 513.5 and 514.5 round to 514. The replay covers their immediate FP32
neighbors and requires all 11 raw outputs to match the capture and exact
rational reference. The ties-away control changes exactly two outputs,
at 0.5 and 514.5.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1350_installed$'` from the build directory.
