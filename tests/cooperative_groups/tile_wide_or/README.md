# Four-lane tile bitwise OR on 64-bit operands

This fixture uses Cooperative Groups `reduce` with `tiled_partition<4>`
and `bit_or<unsigned long long>`. Earlier GB10 job 357 covered OR with high
and low words derived from a common input. The new vectors vary the words
independently, yielding high-only, low-only, mixed and all-zero results.

Each mode emits a 2,048-byte record containing four blocks of 32 lanes.
Only the first tile in each block writes its result. The checker compares
all 16 active results, 112 inactive values and 256 guards against frozen
expectations. Reducing only the low word changes exactly eight active
results. CTest runs ascending, descending and seeded schedules against
the installed package.

Spark A GB10 job 1120 captured both records with CUDA 13.5.79. CTest
checks each capture against the frozen CPU expectation before replay.
To rebuild the capture executable, run
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_or`.
