# Deep `cp.async` waits

A wait for all but the last N groups, with N from 0 to 63 and beyond, among groups of which most have no copy. Other fixtures stop at 8 groups.

- **[main.cu](main.cu):** each lane commits 72 groups, eight of them with a copy, and waits. Up to five more groups follow, up to two copies among them, and a second wait of another depth. The copies are where it matters: in the last group that a wait brings, in the first that it leaves, and next to them.
- **Numbers:** 0, 1, 7, 8, 9, 15, 16, 31, 32, 33, 62, 63, 64, 65, 1000 and -1, each as the first wait with each as the second. `cp.async.wait_group` takes 63 for a number above it or below 0, as the machine code of nvcc for the same file shows. `__pipeline_wait_prior` takes 8 for all but 0 to 7.
- **Who looks:** the lane itself behind each wait, then a lane of the other warp behind the block's barrier, and that one again when all is there. Each copy has a guard on both sides.
- **[cases.py](cases.py)** works out the 622,896 settled words. A GB10 gave them (CUDA 13.5, `sm_121`), the same in two runs. The emulator does from an installed and moved package, with and without the race check, in five orders of the lanes.
- **Not compared with the device:** 65,232 words in flight. On the GB10 61,168 of them had come already. In the emulator they must be the pattern 0xA5.
- **Control:** each wait below 63 one group deeper, on the GB10 too. **Six faults** must be noticed, such as 64 that is not held to 63.

On a device: `python3 -IB check.py cases cases.bin && nvcc -std=c++17 -O3 -arch=sm_121 main.cu -o words && ./words cases.bin > out && python3 -IB check.py judge out`.
