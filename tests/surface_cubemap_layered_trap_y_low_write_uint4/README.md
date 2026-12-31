# Low-Y layered cubemap uint4 Trap writes

Spark A gate 1974 captured five isolated Trap writes on flattened
face 7 of a two-cube array. Both negative-Y cases at X=16 bytes and
the negative-X control at Y=0 returned CUDA illegal address 700 at
synchronization. The legal row-0 neighbor and the transposed write
each completed and returned a full 768-byte backing snapshot.

The installed CTest relocates the package before linking its consumer.
It checks the native statuses and exact legal writes, and requires a
surface-boundary abort for each emulator fault. Shared memory lets it
check all 768 backing bytes and both CPU guards after each abort.
The native fault records contain status only.

The replay checks that each legal write changes exactly 16 bytes.
It rejects the transposed write when substituted for the legal row-0
neighbor and detects independent prefix and suffix guard faults.

Build capture.cu with CUDA 13.5 for sm_121a, then use run_capture.sh
through gpuq on Spark A to reproduce gb10_results.txt.
