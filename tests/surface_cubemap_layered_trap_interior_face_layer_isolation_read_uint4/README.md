# GB10 adjacent-layer cubemap uint4 reads

Spark A gate 2112 captured CUDA 13.5 behavior on sm_121a. At byte X=16
and row 0, a pointer-out Trap read selects local face 1 in cube layers
0 and 1. Flattened face 1 returns c1010100–c1010103, and flattened
face 7 returns c1070100–c1070103. All 768 backing bytes stay unchanged.

The installed CTest relocates the package before linking its consumer.
The replay compares both complete GB10 records, rejects the other
layer's return words in each direction and checks both CPU guards
with independent corruption controls.

To regenerate the capture, compile capture.cu with nvcc -arch=sm_121a
and run run_capture.sh with the executable and output path through gpuq.
