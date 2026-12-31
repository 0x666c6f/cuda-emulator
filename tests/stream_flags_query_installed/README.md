# Installed Runtime default stream flags query

The relocated C++17 consumer calls public cudaStreamGetFlags on the default
stream with a null stream handle. CUDA 13.5 returns flags through an unsigned
integer pointer. The retained GB10 capture supplies the exact default flags, 0,
for the same handle. The fixture checks success separately and compares all
bytes on both sides of the output. The GB10 capture supplies only the flag value.

The fault control substitutes cudaStreamNonBlocking (1) in the observed row.
Run ctest --test-dir BUILD_DIR -R '^stream_flags_query_installed$' after building
with CUDA_EMULATOR_FIXTURES=ON.
