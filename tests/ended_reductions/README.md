# Reductions with lanes that have ended

The nine `__reduce_*_sync` of `sm_80_rt.h` over masks that name lanes which have ended. CUDA's text says that such lanes are left out, and this asks a GB10.

- `check.py` has 960 cases, 192 of each kind: the whole warp, two to six groups, one group while the others do not call, masks of which one or two lanes are left, and, to compare, no lane that has ended. It works out each answer from the lanes that are left. A lane that has ended would have given 0, all bits, or the least or largest `int`, and so changes most answers if it counts.
- `reference.h` does the same with a host thread for each lane, apart from `check.py` and the emulator.
- **On a GB10** (`sm_121`, driver 580.196.07, 29 December 2026) all 276,480 words of the nine operations are those of both, in two runs of an `sm_121 -O3` build of CUDA 13.5 and one of an `sm_90 -O1` build of 13.0. `golden.txt` has their digests.
- **The control,** `-DENDED_TAKE_PART`: these lanes go on and give their values. The GB10 and the reference then give exactly the words with them, and of 30,720 words of an operation 6,216 to 9,391 are not the right ones.

Every case is defined: each lane that calls is in its mask, and all lanes of a mask name the same one.

The emulator is right in all 45 pairs of an operation and a kind, without the race check and with it at `-O0` and `-O3`, and in the control gives the words with the ended lanes. `tests/warp_reductions/falsify.py` has the fault where such a lane is waited for.

```sh
g++ -std=c++17 -O1 -pthread -U_FORTIFY_SOURCE -DREFERENCE host.cpp -o reference && python3 -IB check.py ./reference
g++ -std=c++17 -O1 -pthread -U_FORTIFY_SOURCE -DREFERENCE -DENDED_TAKE_PART host.cpp -o control && python3 -IB check.py --control ./control
nvcc -std=c++17 -O3 -arch=sm_121 device.cu -o device
python3 -IB check.py --cases cases.bin && ./device cases.bin 0 > and.bin && python3 -IB check.py --judge 0 and.bin   # operations 0 to 8
```
