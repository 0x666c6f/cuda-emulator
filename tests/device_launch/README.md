# Launches from inside a kernel

CUDA calls this dynamic parallelism. [device_launch.h](../../emu/device_launch.h) has it, and [launches.cu](launches.cu) is the same source for nvcc and for the emulator.

| Group of the output | What it shows |
|---|---|
| `tree`, `deep` | A launch is over when those it made are over, and only then the next one of its stream starts. 121 launches in five levels, and 41 one in the other |
| `one stream` | Twelve launches keep their order, though the later ones are shorter |
| `memory between` | `cudaMemcpyAsync` and `cudaMemsetAsync` keep their place between launches, and the codes they return |
| `tails` | Launches into `cudaStreamTailLaunch` start when all else of their grid is over |
| `sizes` | 20 sizes at and past the limits. A launch takes 49,152 bytes of shared memory and no more. `cudaErrorInvalidConfiguration` for the others |
| `many` | 96 threads launch at once: blocks of 5 × 1 to 5 × 4 threads, a barrier, shared memory and a struct as an argument |
| `split` | A range of 9,600 numbers, split by launches until it is short |

| Part of `check.py` | What it holds |
|---|---|
| `replay` | The digests of a GB10 in [gb10.txt](gb10.txt), in four orders of blocks and warps, and with four blocks side by side |
| `races` | The same with the race check |
| `stops` | Seven misuses, each with its message, and one use that is allowed |
| `faults` | Three changes of the scheduler, one at a time |

One GB10 (`sm_121a`, CUDA 13.5) gave the digests on 30 December 2026, ten times the same. `cudaMemsetAsync` from a kernel wrote 0 there for every value, in ten runs of 1 to 60,000 bytes, and returned success. The emulator stops at another value than 0. From this folder:

```sh
nvcc -O2 -std=c++17 -rdc=true -arch=sm_121a launches.cu -o launches -lcudadevrt && ./launches a
python3 -IB check.py digests a      # the lines of gb10.txt
```
