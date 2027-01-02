# Installed FP32 to uint32 toward-zero rounding around 769

GB10 job 1376 captured seven words. Three retained anchors were authenticated
against the generic-source and rounding-suite GB10 column digests. Each word
is a little-endian uint32 toward-zero result.

The immediate predecessor of 769 truncates to 768. Exactly 769 and its
immediate successor both truncate to 769. All ten raw outputs must match
the capture and exact rational reference. Substituting nearest-even changes
four outputs, and signed conversion changes one at 2^31.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^float2uint_job1376_installed$'` from the build directory.
