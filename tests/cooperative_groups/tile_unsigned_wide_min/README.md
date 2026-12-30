# Unsigned 64-bit minimum on four-lane tiles

This fixture uses Cooperative Groups `reduce`, `tiled_partition<4>` and
`less<unsigned long long>`. Earlier GB10 job 357 covered unsigned minimum
with high and low words derived from a common input. The new vectors include
mixed and uniform sign bits, candidates tied in the upper word, and a
comparison where the upper and lower words order the operands differently.

Each 2,048-byte record has four blocks of 32 lanes. Only the first tile
in each block writes its result. The checker compares all 16 active
results, 112 inactive values and 256 guards against frozen CPU expectations.
Comparing as signed changes eight active results. CTest runs ascending,
descending and seeded schedules from the installed package.

Spark A GB10 job 1136 captured both records with CUDA 13.5.79. CTest
checks each capture against the frozen CPU expectation before replay.
To rebuild the capture executable, run
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_unsigned_wide_min`.
