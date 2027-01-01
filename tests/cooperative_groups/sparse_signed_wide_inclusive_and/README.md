# Signed 64-bit inclusive AND across a sparse coalesced group

The group contains lanes 2, 7, 13, 22, 28 and 31 (mask `0x90402084`).
It scans signed 64-bit operands with the public `bit_and<long long>`
operator. Upper bits change across successive prefixes, including the
sign bit at lane 22. Lane 31 finishes at `0x00f0000000000001`.

GB10 gate 3956 captured this source with CUDA 13.5.79 for sm_121a.
The two nominal runs gave the same 768 bytes. The replay compares
the nominal result and both control captures with the CPU output
and an independent oracle. The physical-rank control changes six
rank fields. Wrong OR changes five prefixes. All 64 guards and
26 inactive records must survive in every run.

The same literal CTest is available at the repository root and in
this standalone consumer when CMAKE_PREFIX_PATH points to an
installed emulator package.
