# Installed FP64 to uint64 positive halfway replay

The public nearest-even and toward-zero conversions are checked at 64 inputs,
including the last positive half-integer below 2^52. At 4503599627370495.5,
nearest-even returns 4503599627370496 and toward-zero returns 4503599627370495.

The golden contains 64 little-endian pairs of uint64 results, nearest-even
first, paired in the order of the exact rational expectations in words.tsv.
GB10 job 1133 captured 61 pairs with CUDA 13.5 for sm_121 using
--fmad=false and --ftz=false. Job 695 supplies the other three pairs.
The toward-zero substitution must match its own golden and differ from
nearest-even on exactly 15 inputs.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES, build the package libraries,
then run CTest for double2ull_job1133_installed. The test relocates the
installed package and consumer before replay.
