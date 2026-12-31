# Installed FP64 to int32 negative halfway replay

The fixture tests nearest-even and toward-zero conversion of negative
FP64 inputs near -2^30 and -2^31. At -2147483643.5, nearest-even gives
-2147483644 and toward-zero gives -2147483643. Both modes are checked
at the adjacent encodings as well.

The golden file contains 87 little-endian pairs of 32-bit results,
nearest-even first. GB10 job 1111 captured 84 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. Job 695 supplied two retained
pairs and the earlier FP64 rounding capture supplied one. The TSV
records exact-rational expectations as signed integer bits.
Toward-zero substitution must change exactly 36 results and match its
own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for double2int_job1111_installed. The test
relocates the installed package and consumer before replay.
