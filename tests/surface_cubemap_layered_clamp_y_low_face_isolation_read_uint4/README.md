# Face isolation for low-Y uint4 reads on a layered cubemap

Spark A gate 1902 captured seven pointer-out reads at byte X=16
in a two-cube array with six 2 × 2 faces per cube. The cases are
Clamp at Y=-1 and Y=-2 on flattened faces 7 and 8, Zero at both
offsets on face 7, and legal Trap at row 0 on face 7. Each record
contains four words and all 768 backing bytes after the read.

The installed CTest relocates the package before linking its consumer.
It checks each record against gb10_results.txt. For each Clamp offset,
it substitutes the face-8 result for the corresponding face-7 result
and checks that the comparison rejects it. The prefix and suffix guard
faults run separately in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a and run it on Spark A
through gpuq to reproduce the records.
