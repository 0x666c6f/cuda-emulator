# Layer isolation for high-Y uint4 reads on a 2D layered surface

Spark A gate 1846 captured seven pointer-out reads at byte X=16
in a 3 × 2 × 3 array. The cases are Clamp at Y=2 and Y=3 in
layers 1 and 2, Zero at both offsets in layer 1, and legal Trap
at row 1 in layer 1. Each record contains four words and all 288
backing bytes after the read.

The installed CTest relocates the package before linking its consumer.
It checks each record against gb10_results.txt. For each Clamp offset,
it substitutes the layer-2 result for the corresponding layer-1 result
and checks that the comparison rejects it. The prefix and suffix guard
faults run separately in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a and run it on Spark A
through gpuq to reproduce the records.
