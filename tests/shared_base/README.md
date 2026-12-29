# Shared addresses as numbers

`__cvta_generic_to_shared` with `emu::device_shared_addresses(true)`: not only distances, but the number that a GB10 gives.

- **From a GB10** (CUDA 13.5, `sm_121`): six launches of [kernel.cu](kernel.cu), the last one in clusters of two blocks. [gb10.json](gb10.json) has the digests of all 18,816 words, and `check.py` works out each word by a rule. The numbers are below 2^32 and the same in all blocks. The first variable is at 0x400, the launch memory there or behind the variables, and the window of a block begins at its rank times 2^24.
- **A number kept from another block or kernel** leads to the memory of the block that uses it, as on the GB10.
- **[more.cpp](more.cpp)** has the five variables of [`gb10_replay_cvta`](../gb10_replay/README.md) at the places that a GB10 gave them, 0x400 to 0x6d0, then inline PTX, mbarriers, bulk copies and multicasts with such numbers, and 16 wrong uses that stop.
- **Must fail:** a pointer to shared memory taken as one to global memory, the emulator without the switch, and 8 faults put into it.

What the emulator cannot find out: how many bytes a kernel's own `__shared__` variables take, and their order. The program says both, or the number stops. A total that is wrong gives a wrong place of the launch memory.

On a device, `nvcc -std=c++17 -O3 -arch=sm_121a -x cu main.cpp`, then `./a.out CASE > right.CASE` for 0 to 5 and `check.py judge CASE right.CASE`. Do not build it there with `-DWRONG_SPACE`: that has no defined result.
