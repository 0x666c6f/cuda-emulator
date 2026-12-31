# GB10 negative-face layered cubemap uint4 Trap writes

Spark A gate 2056 captured CUDA 13.5 behavior on sm_121a. Faces -1 and -2
at byte X=16, row 0, and the independent X=-16 control at face 0 return
illegal address 700 at device synchronization. The legal face-zero
write changes bytes 16 through 31 and preserves the other 752 bytes.
The legal transposed control also captures all 768 bytes.

The installed CTest relocates the package before linking its consumer.
After each emulator abort, the replay checks all 768 backing bytes and
both 96-byte guards via shared memory. Native fault records contain only
the synchronization status. The replay rejects the transposed result as
a substitute for the legal write and detects each guard fault separately.

To regenerate the capture, compile capture.cu with nvcc -arch=sm_121a
and run run_capture.sh with the executable and output path through gpuq.
