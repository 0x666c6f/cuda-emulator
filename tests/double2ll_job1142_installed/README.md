# Installed FP64 to int64 negative halfway replay

GB10 job 1142 captured 54 input pairs. Job 695 supplies three retained pairs.
The binary stores little-endian 64-bit results in the order of words.tsv,
with nearest-even first and toward-zero second. The replay compares both
modes against the capture and the exact rational reference.

At −4503599627370495.5, nearest-even returns −4503599627370496 and toward-zero
returns −4503599627370495. Substituting toward-zero changes exactly 13 results.

Enable BUILD_TESTING and CUDA_EMULATOR_FIXTURES and build the package.
Run `ctest -R '^double2ll_job1142_installed$'` from the build directory.
