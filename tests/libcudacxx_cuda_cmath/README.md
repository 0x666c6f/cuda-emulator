# `<cuda/cmath>` in a kernel: `round_down`, `neg`, `ipow` and `prev_power_of_two`, with the answers of a GB10

`cuda_cmath.cu` calls, in a kernel and for 4,096 rows with edge values, `cuda::round_down`, `cuda::neg`, `cuda::ipow` and `cuda::prev_power_of_two` of `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`, `int64_t` and `uint64_t`. `ipow` of unsigned types wraps, of signed ones stays in range (bases -5 to 5), and takes negative exponents too.

- The other functions of `<cuda/cmath>` (`ceil_div`, `round_up`, `ilog2`, `ilog10`, `isqrt`, `uabs`, `mul_hi`, `fast_mod_div`, `is_power_of_two`, `next_power_of_two`) are in the cases of tests/libcudacxx, and `sincos` in tests/libcudacxx_cmath_float.
- **GB10:** gate 2823, twice the same, every bit. **Python:** each word is the exact value: a negative exponent gives 0, but for base 1.
- **Control:** `-DFAULT_ROUND_UP` calls `round_up` in place of `round_down`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cuda_cmath.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_cmath_replay` holds the answers to gb10.txt, `libcudacxx_cuda_cmath_faults` builds the program with each of -DFAULT_ROUND_UP and requires that each misses them,
and `libcudacxx_cuda_cmath_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
