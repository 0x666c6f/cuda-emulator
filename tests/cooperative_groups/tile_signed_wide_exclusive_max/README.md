# Signed 64-bit tile exclusive maximum with a seed

CUDA 13.5 exposes an unseeded `cooperative_groups::exclusive_scan`.
The fixture records that scan with `greater<long long>` and an explicitly
seeded result computed from it. Rank zero records the raw value zero and
the seed separately. Later ranks combine the seed with the raw prefix using
the same maximum operator.

The unsigned comparison control changes three raw prefixes and five seeded
prefixes. Each 3,072-byte record also checks 224 inactive result words and
256 guards. The relocated CTest runs ascending, descending and seeded
schedules against the byte-exact Spark A GB10 job 1222 captures and
independent CPU expectations.

Build the unchanged probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_signed_wide_exclusive_max`.
