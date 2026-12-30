# The `__nv_atomic` functions

nvcc's atomics with an order and a scope, in [emu/nv_atomics.h](../../emu/nv_atomics.h). nvcc knows them without a header since CUDA 12.8.

- **Values** (`kernel.cu`, `main.cpp`): 13 types of 8 to 128 bits, `float`, `double` and an enum among them, by the 24 forms of the functions that have a word. Each in global and in shared memory with 512 inputs: all pairs of 16 special values, and random ones. The words are the result, the 16 bytes around the word, whether a `compare_exchange` stored, and guards.
- **Every order with every scope** on `int`, for the same 24 forms.
- **Together:** 512 threads of four blocks at the same words of 8 to 128 bits. Each number of a count has to come up once. Two blocks also pass 128 messages by release and acquire, and each lane of a pair stores and then reads the other's word with `seq_cst`: not both may come first.
- **[gb10.txt](gb10.txt)** is the SHA-256 of what a GB10 gave (CUDA 13.5, `sm_121`), the same in two runs. `check.py` works out each word by a rule of its own too. The emulator gives them with and without the race check, in three orders of the lanes and blocks.
- **Orders and scopes** (`races.cpp`): 996 launches under the race check. Ten kinds of access with each scope, in one block, two blocks, a cluster and two clusters. Eight pairs of a write and a read with each pair of orders, fences of each order and scope, the order of a `compare_exchange` that fails, a lane that reads the `expected` of another one, and the calls that stop. This is of the CPU alone and says nothing of a device's order.
- **`expected`** ([expected](expected/main.cu)): what a `compare_exchange` leaves there, for all 24 pairs of a success and a failure order, on 1 to 16 bytes and by both functions. It is a variable of the lane, in shared or in global memory, or the word itself. nvcc stores what was found each time and not only where the exchange fails, so the word itself has its old value again behind an exchange that succeeds. 614,400 words of a GB10, from an installed and moved package, in five orders of the lanes with and without the race check. A program that loses `expected` gives the words of the same one on the GB10, and seven faults in the header must be found.
- **Faults:** 23 put into the emulator must be found, 9 by the values and 14 by the race check. Eight calls that nvcc refuses must not compile.

On a device: `nvcc -std=c++17 -O3 -arch=sm_121 -x cu main.cpp -o words && ./words > out && python3 -IB check.py judge out`.
