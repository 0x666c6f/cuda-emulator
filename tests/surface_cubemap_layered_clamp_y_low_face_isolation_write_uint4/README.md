# Face isolation for low-Y uint4 writes on a layered cubemap

Spark A gate 1949 captured seven isolated writes at byte X=16 in
a two-cube array with six 2 × 2 faces per cube. The cases are Clamp
at Y=-1 and Y=-2 on flattened faces 7 and 8, Zero at both offsets on
face 7, and legal Trap at row 0 on face 7. Each record contains all
768 backing bytes after a write from the same seed.

The installed CTest relocates the package before linking its consumer.
It checks each record against gb10_results.txt. Clamp and legal Trap
change 16 bytes at the intended location and leave 752 untouched.
Zero leaves all 768 bytes unchanged. The replay rejects the captured
face-8 result when substituted for face 7 at either Clamp offset.
The prefix and suffix guard faults run separately in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a and run it on Spark A
through gpuq to reproduce the records.
