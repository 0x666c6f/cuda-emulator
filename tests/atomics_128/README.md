# Atomics of 128 bits

`atomicCAS` and `atomicExch` of `crt/sm_90_rt.h` with `_block` and `_system`, and the six functions `__u128Atomic…` on `void*` that they call. [../atomics_wide](../atomics_wide/README.md) has their answers for many inputs. This is about what a kernel may write, and what is left in memory.

- **Types:** a struct of two words, one without a default constructor, one whose `&` gives no address, `uint4` and `unsigned __int128`. One aligned to 8, one that is not copied bit by bit and one of 32 bytes have no such function, and that is no error by itself: `std::void_t` can ask. With `__NV_DISABLE_128_ATOMICS` there is none at all.
- **Compares:** equal, one bit unlike in the low or the high half, the halves exchanged, and only one half equal. Each in global and in shared memory, with the returned word, the stored word and two guards of 8 bytes on either side.
- **Together:** 128 threads count one word over the end of its low half.
- **[gb10.txt](gb10.txt)** is the SHA-256 of the 442,370 words of 64 bits that a GB10 gave (CUDA 13.5, `sm_121`), the same in three runs and in C++20. `check.py` also works out each word by a rule.
- **8 faults** put into the emulator must be found, among them exchanged halves of the result, of the new value and of the compare.

On a device: `nvcc -std=c++17 -O3 -arch=sm_121 -x cu main.cpp -o words && ./words > out && python3 -IB check.py judge out`.
