# Installed FP64 to int32 positive halfway replay

The fixture tests nearest-even and toward-zero conversion of FP64
inputs just below INT32_MAX. At 2147483643.5, nearest-even gives
2147483644 and toward-zero gives 2147483643. Both modes are checked
at the neighboring binary64 inputs and at INT32_MAX itself.

The golden file contains 65 little-endian pairs of 32-bit results,
nearest-even first. GB10 job 1126 captured 63 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. Job 695 supplied the two
retained upper-bound pairs. The TSV stores exact-rational expectations
as signed integer bits. Toward-zero substitution must change
exactly 27 results and match its own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for double2int_job1126_installed. The test
relocates the installed package and consumer before replay.
