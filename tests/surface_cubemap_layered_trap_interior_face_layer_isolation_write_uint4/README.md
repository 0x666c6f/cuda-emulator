# GB10 adjacent-layer cubemap uint4 writes

Spark A gate 2091 captured CUDA 13.5 behavior on sm_121a. Both cases
use identical seeds, payload, X=16 bytes and Y=0, with local face 1
in cube layer 0 or 1. Flattened face 1 changes bytes 80–95, and
flattened face 7 changes bytes 464–479. The other 752 bytes must
stay unchanged in each case.

The installed CTest relocates the package before linking its consumer.
It compares all 768 backing bytes per case with the GB10 captures,
rejects both swapped-layer results and detects both CPU guard faults.

To regenerate the capture, compile capture.cu with nvcc -arch=sm_121a
and run run_capture.sh with the executable and output path through gpuq.
