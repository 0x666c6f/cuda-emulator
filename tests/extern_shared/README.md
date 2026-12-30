# Shared memory of the launch, by the names of the kernels

`extern __shared__ T s[];` in kernels that nvcc and g++ both take as they are. `tools/shared_memory.py` gives the names their memory at the link.

- [kernel.cu](kernel.cu): names of a file, a namespace, an unnamed namespace, a function and a template, for 8, 16, 32 and 64 bits and a struct, next to an array with a size of its own, up to the 101,376 bytes that the emulator allows.
- [golden.txt](golden.txt): what a GB10 wrote for the nine launches (CUDA 13.5). [check.py](check.py) compares with 1, 3 and 7 blocks at once, at `-O0`, `-O2` and with the race check.
- [controls.cpp](controls.cpp): a race and a store past the end stop, and so does a second shared memory by `emu::shared_region()`. A function with two of the names is refused, and without the flags nothing links.

On a GB10:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -x cu tests/extern_shared/main.cpp -o launches && ./launches
```
