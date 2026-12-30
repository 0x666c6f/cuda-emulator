# From an address back to a pointer, and the old names of the block votes

`__cvta_shared_to_generic`, `__cvta_local_to_generic`, `__cvta_global_to_generic` and `__cvta_generic_to_local`, with the four questions in which memory an address is; and `syncthreads_count`, `syncthreads_and` and `syncthreads_or`.

- [kernel.cu](kernel.cu) is one file for nvcc and g++. Six objects: global memory, two `__shared__` arrays, the shared memory of the launch and two local arrays. Each thread goes there and back with the start, its element and the end, with 64 and with 32 bits, reads each byte by its distance and writes through the way back. Then eight patterns of votes by the old names and the ones with underscores.
- [cluster.cpp](cluster.cpp): the same for a place in the other block of a cluster.
- [check.py](check.py) works out all 116,480 and 1,152 words from the sizes and places alone. **A GB10 gave these words** (CUDA 13.5, `sm_121a -O3`), and `golden.txt` has their digests. The emulator gives them at `-O0`, `-O2` and with the race check, with one block at a time and three side by side. No word is an address.
- [stops.cpp](stops.cpp): 26 wrong uses stop, with the race check too. Numbers of another block, of another lane or of another memory were not run on a device, as CUDA does not define them.
- Two controls, a byte too far and one vote turned round, are noticed. `--faults` puts 11 faults into the emulator, one at a time, and each is noticed.

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -x cu main.cpp -o main && ./main > main.words
nvcc -std=c++17 -O3 -arch=sm_121a -x cu cluster.cpp -o cluster && ./cluster > cluster.words
python3 -IB check.py --judge main.words cluster.words
python3 -IB check.py --faults g++
```
