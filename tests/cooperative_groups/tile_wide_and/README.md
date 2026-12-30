# Four-lane tile bitwise AND on 64-bit operands

The CUDA 13.5 Cooperative Groups guide documents `bit_and` as a reduction
operator. This fixture uses `reduce` with `tiled_partition<4>` and
`bit_and<unsigned long long>`. Earlier GB10 job 357 exercised the same
operator with high and low words generated from one shared input. This
fixture varies the words independently and covers high-only, low-only,
nonzero in both words, and all-zero results.

Each mode emits a 2,048-byte record containing four blocks of 32 lanes.
Only the first tile in each block writes its result. The checker compares
all 16 active results, 112 inactive values and 256 guards against frozen
expectations. Reducing only the low word changes exactly the eight active
results with a nonzero expected high word. CTest runs ascending, descending
and seeded schedules from the installed package.

Spark A GB10 job 1114 captured both records with CUDA 13.5.79. CTest
checks them against the frozen CPU expectations before running either
replay. To rebuild the capture executable, run
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_wide_and`.
