# Installed FP64 to uint32 positive halfway replay

The fixture tests nearest-even and toward-zero conversion of FP64
inputs just below UINT32_MAX. At 4294967291.5, nearest-even gives
4294967292 and toward-zero gives 4294967291. Both modes are checked
at the neighboring binary64 inputs and at UINT32_MAX itself.

The golden file contains 65 little-endian pairs of 32-bit results,
nearest-even first. GB10 job 1119 captured 63 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. Job 695 supplied the two
retained upper-bound pairs. The TSV stores exact-rational expectations
as unsigned integer words. Toward-zero substitution must change
exactly 27 results and match its own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for double2uint_job1119_installed. The test
relocates the installed package and consumer before replay.
