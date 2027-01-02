# Unsigned 64-bit inclusive XOR in sparse coalesced groups

The four masks select 3, 5, 4 and 1 lanes. Each participating row records
its compact rank, group size and prefix at its physical lane index.
Pairs repeat bits in the upper word, lower word, or both words. OR
retains these bits and changes nine prefixes. The singleton is unchanged.

Both records check all 115 inactive rows and 256 surrounding guard words.
CTest uses ascending, descending and seeded schedules against both
3,072-byte captures from GB10 job 1374 and checks them against independent
CPU expectations. Build the unchanged probe
with `nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_inclusive_xor`.
