# Signed 64-bit maximum on four-lane tiles

This fixture uses Cooperative Groups `reduce`, `tiled_partition<4>` and
`greater<long long>`. Earlier GB10 job 357 covered signed maximum with
high and low words derived from a common input. The new vectors distinguish
ordering across the sign bit and across the 32-bit word boundary. They
include the signed minimum and maximum, all-negative and nonnegative tiles,
and candidates tied in the upper word.

Each of the two 2,048-byte records has four blocks of 32 lanes. Only the
first tile in each block writes its result. The checker compares all 16
active results, 112 inactive values and 256 guards against frozen CPU
expectations. Comparing as unsigned changes eight active results. CTest
runs ascending, descending and seeded schedules from the installed package.

Spark A GB10 job 1128 captured both records with CUDA 13.5.79. CTest
checks each capture against the frozen CPU expectation before replay.
To rebuild the capture executable, run
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_signed_wide_max`.
