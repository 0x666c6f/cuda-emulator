# Last-X low-Y uint4 reads on a 2D layered surface

Spark A gate 1804 captured six pointer-out reads in layer 1 of a
3 × 2 × 3 array. The cases are legal Trap reads at X=32 and X=16
in row 0, plus Clamp and Zero reads at X=32 and Y=-1 or Y=-2.
Each record contains four words and all 288 backing bytes after
the read.

The installed CTest relocates the package before linking its consumer.
It compares the complete records to gb10_results.txt. It substitutes
the actual X=16 result for both Clamp results to verify rejection.
The prefix and suffix guard faults run separately in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a and run it on Spark A
through gpuq to reproduce the records.
