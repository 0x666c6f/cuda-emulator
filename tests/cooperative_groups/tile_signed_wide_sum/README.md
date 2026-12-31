# Signed 64-bit tile sum with cancellation

Four-lane tiles reduce signed 64-bit values with `cooperative_groups::plus<long long>`.
Independent positive and negative upper words interact with the low-word carry
to produce a small positive sum, a sum with two carries, a negative sum and
exact zero. Every nonempty subset of each tile fits in signed 64 bits, so
any tree of intermediate sums is representable.

The low-word-only control sums the unsigned low words and zero-extends the
result. It changes eight active results. Each 2,048-byte record checks 112
inactive values and both guards for all 128 lanes.

The installed CTest checks the byte-exact Spark A GB10 job 1159 records and
independent CPU expectations under ascending, descending and seeded schedules.
Build the unchanged probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_signed_wide_sum`.
