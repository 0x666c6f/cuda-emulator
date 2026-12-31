# Installed FP32 to uint32 positive halfway replay

The fixture tests nearest-even and toward-zero conversion of positive
FP32 inputs around 2^22 and 2^23, where binary32 spacing changes.
At 8388607.5, nearest-even gives 8388608 and toward-zero gives 8388607.
Both rounding modes are checked for the adjacent encodings.

GB10 job 1105 captured all 48 little-endian pairs of 32-bit results,
nearest-even first, with CUDA 13.5 for sm_121 using --fmad=false and
--ftz=false. The fixture uses inputs outside the job 1058 corpus. The
TSV records the exact-rational expectations as unsigned integer words.
Toward-zero substitution must change exactly 11 results and match its
own golden words.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the three package
libraries, and run CTest for float2uint_job1105_installed. The test
relocates the installed package and consumer before replay.
