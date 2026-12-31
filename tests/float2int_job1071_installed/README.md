# Installed FP32 to int32 rounding replay

The fixture tests nearest-even and toward-zero conversion of finite
in-range FP32 inputs. It checks both signed zeros, halfway ties and
adjacent inputs, the exact lower endpoint of −2³¹, and the largest
binary32 below +2³¹ (2³¹−128).

The golden file contains 293 little-endian pairs of 32-bit results,
nearest-even first. GB10 job 1071 captured 287 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. GB10 job 409 records 99 and
101 supply six retained pairs. The TSV records inputs and independent
exact-rational expectations. Substituting toward-zero rounding must
change exactly 92 results while matching its own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for float2int_job1071_installed. The test
relocates the installed package and consumer before replay.
