# The address of another lane's variable

`__isLocal`, `__isGlobal`, `__isShared`, `__isConstant` and `__isGridConstant` for a pointer that another lane handed over. In the emulator each lane has a stack of its own, and the predicates knew only the asking lane's: a neighbour's variable was global memory.

- **[main.cu](main.cu)** is one file for nvcc and g++. Each of 96 lanes hands over an object in local, shared, launch and global memory, a plain and a `__grid_constant__` parameter. Lanes 0, 1, 31, 32, 63 and 95 places away ask where it is, take the distances to its start and end, and, for shared memory and `__grid_constant__`, the numbers. No lane reads what another one has in local memory, as CUDA does not define that.
- **[gb10.txt](gb10.txt)** has the digests of the 10,656 words that a GB10 gave (CUDA 13.5, `sm_121`), the same in two runs, and those of the control. `check.py` works out each word. The emulator gives them from an installed and moved package, with and without the race check, in four orders of the lanes.
- **Control:** the lanes' own objects in shared memory.
- **[stops.cpp](stops.cpp):** another lane's address used as global memory or as the lane's own stops.
- **Five faults** in the emulator must be found.

On a device: `nvcc -std=c++17 -O3 -arch=sm_121 main.cu -o words && ./words > out && python3 -IB check.py judge out`.
