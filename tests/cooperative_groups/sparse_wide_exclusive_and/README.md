# Unsigned 64-bit exclusive AND in sparse coalesced groups

Four masks select 2, 6, 1 and 3 lanes. Each participating record contains
its compact rank, group size and the AND of only the preceding inputs.
CUDA's rank-zero result is zero, including the singleton. In the six-lane
group the last operand is zero and the final exclusive prefix retains
bit 63 and bit 0 from earlier inputs.

The inclusive AND control changes all 12 active results. The exclusive
OR control changes five. All three 3,072-byte records check 116 inactive
rows and 256 guards. CTest replays three schedules against the Spark A GB10 job
1410 captures and checks those captures against CPU expectations. Build the
unchanged probe with
`nvcc -std=c++17 -arch=sm_121a fixture.cu -o sparse_wide_exclusive_and`.
