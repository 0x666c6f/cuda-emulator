# Unsigned 64-bit exclusive XOR in sparse coalesced groups

Four masks select 3, 5, 4 and 1 lanes. Each participating
row records its compact rank and group size at its physical lane index.
Rank zero returns zero, including the singleton. The final participant
sets bits absent from all earlier inputs, in both 32-bit words. Its bits
stay out of every exclusive prefix.

The OR control retains repeated bits and changes six prefixes. Both
3,072-byte records check 115 inactive rows and 256 guards. CTest uses
ascending, descending and seeded schedules against both captures from
GB10 job 1391 and checks them against CPU expectations. Build the unchanged probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_exclusive_xor`.
