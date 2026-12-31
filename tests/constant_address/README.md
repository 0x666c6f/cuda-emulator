# Constant memory and `__grid_constant__` parameters by their addresses

`__isConstant`, `__isGridConstant`, `__cvta_generic_to_constant`, `__cvta_constant_to_generic`, `__cvta_generic_to_grid_constant` and `__cvta_grid_constant_to_generic`, behind [tools/constant_memory.py](../../tools/constant_memory.py), which finds the marked variables and parameters in unchanged source.

- **[main.cu](main.cu)** is one file for nvcc and g++. Ten constants of other sizes and alignments, some `const`, `static` or in namespaces, and five parameters of two kernels, one a template. Each of 64 lanes asks for its own byte in which memory it is, takes its number and the start's, goes back and reads it. Plain parameters, local, shared and global variables are asked too.
- **[gb10.txt](gb10.txt)** has the digests of the 8,064 words that a GB10 gave (CUDA 13.5, `sm_121`), the same in two runs, and those of the control. `check.py` works out each word from the sizes and alignments. The emulator gives them from an installed and moved package, with and without the race check, in three orders of the lanes.
- **Control:** the same questions about copies in local memory.
- **[order.cu](order.cu):** nvcc does not put constants in the order of the source. Those of no namespace come first, then one namespace after the other, and in each the inner ones before its own. Checked against nvcc's PTX for 18 variables.
- **[stops.cpp](stops.cpp):** wrong uses stop. Marks that the tool cannot follow are refused with their line.
- **Ten faults** in the tool and the headers must be found.

On a device: `nvcc -std=c++17 -O3 -arch=sm_121 main.cu -o words && ./words > out && python3 -IB check.py judge out`.
