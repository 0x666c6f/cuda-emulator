# The barrier of a cooperative launch

- [kernel.cu](kernel.cu) is one file for nvcc and the emulator. Each round, every thread writes a word, meets all blocks, reads a word of another block and meets them again before it writes the next one. So a round has two generations, and a barrier that lets one block go early gives other words. The second kernel arrives and waits in two parts, with a different amount of work between them in each block.
- [grid.h](grid.h): `this_grid()` is CUDA's own on a device. In the emulator it is a small stand-in, only for these tests.
- [check.py](check.py) works out all 7,552 words round by round, without threads. **A GB10 gave these words** with `cudaLaunchCooperativeKernel` (CUDA 13.5, `sm_121a -O3`) for grids of 1, 2, 5 and 2 x 3 x 2 blocks, and `golden.txt` has their digest. The emulator gives them in five warp orders, at `-O0`, `-O2` and with the race check.
- Three controls leave out the first barrier, leave out the second, or read before the wait. Each gives more than 1,800 other words in the emulator.
- [stops.cpp](stops.cpp): 16 wrong uses stop. Two counts in memory that outlives the abort say how many threads wrote before the barrier and behind it. Behind it none did. A launch with too few blocks side by side leaves nothing at all. These were not run on a device.
- `--faults` puts 12 faults into the emulator, one at a time, and each is noticed.

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -x cu main.cpp -o main && ./main > words && python3 -IB check.py --judge words
python3 -IB check.py --faults g++
```
