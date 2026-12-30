# Signed 64-bit minimum on four-lane tiles

This fixture uses Cooperative Groups `reduce`, `tiled_partition<4>` and
`less<long long>`. Earlier GB10 job 357 covered signed minimum with high
and low words derived from a common input. The unsigned minimum fixture
from job 1136 also uses signed ordering as its control. These new vectors
exercise a signed minimum just above the lower bound against zero, a tie
between upper words with different low-word sign bits, and opposing
upper- and lower-word ordering among negative operands.

Each 2,048-byte record has four blocks of 32 lanes. Only the first tile
in each block writes its result. The checker compares all 16 active
results, 112 inactive values and 256 guards against the frozen GB10 captures and independently computed expectations.
Comparing as unsigned changes eight active results. CTest runs ascending,
descending and seeded schedules from the installed package.

Spark A GB10 job 1145 captured both records using CUDA 13.5 for sm_121a.
Compile the same source using `nvcc -std=c++17 -arch=sm_121a fixture.cu -o tile_signed_wide_min`.
