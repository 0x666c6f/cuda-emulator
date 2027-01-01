# Last-X high-Y uint4 reads on a 2D layered surface

Spark A gate 1775 captured six pointer-out reads at byte X=32 in
layer 1 of a 3 × 2 × 3 array. The cases are legal Trap reads in rows
0 and 1, plus Clamp and Zero reads at Y=2 and Y=3. Each capture records
four words and all 288 backing bytes after the read.

The installed CTest relocates the package before linking its consumer.
It compares the complete records to gb10_results.txt. It substitutes
the actual row-0 result for each Clamp result to verify that both
wrong-row comparisons fail. The prefix and suffix guard faults run
separately in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a and run it on Spark A
through gpuq to reproduce the records.
