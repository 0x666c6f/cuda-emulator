# GB10 layered cubemap high-face uint4 Trap writes

Spark A gate 2040 captured CUDA 13.5 behavior on sm_121a. Faces 12 and 13
and the independent high-X control return illegal address 700 at device
synchronization. The legal face-11 write and transposed control capture
all 768 bytes, with exactly 16 changed bytes in each record.

The installed CTest relocates the package before linking its consumer.
After each emulator abort, the replay checks all 768 backing bytes and
both 96-byte guards via shared memory. Native fault records contain only
the synchronization status. The replay rejects the transposed result as
a substitute for the legal write and detects each guard fault separately.

To regenerate the capture, compile capture.cu with nvcc -arch=sm_121a
and run run_capture.sh with the executable and output path through gpuq.
