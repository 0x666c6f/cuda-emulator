# Installed int32 to FP32 rounding replay

The fixture tests nearest-even and toward-zero conversion of signed
32-bit integers. It checks zero, both signed endpoints and neighbors,
and halfway ties and adjacent inputs near +2^24 and -2^24.

The golden file contains 569 little-endian pairs of 32-bit FP32 words,
nearest-even first. GB10 job 1083 captured 535 pairs with CUDA 13.5 for
sm_121 using --fmad=false and --ftz=false. GB10 job 409 records 77 and
79 supply 34 retained pairs. The TSV records inputs and independent
exact integer expectations. Substituting toward-zero rounding must
change exactly 204 results while matching its own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for int2float_job1083_installed. The test
relocates the installed package and consumer before replay.
