# `<cuda/type_traits>` in a kernel and on the host, with the answers of a GB10

`cuda_type_traits.cu` takes `cuda::is_floating_point_v`, `is_bitwise_comparable_v`, `is_trivially_copyable_v`, `is_vector_type_v`, `is_extended_fp_vector_type_v`, `vector_size_v` and the size of `scalar_type_t` of 16 types: `float`, `double`, `int`, `char`, `bool`, `float4`, `int2`, `uchar3`, `double2`, `longlong4`, a struct with padding and one without, `float[3]`, `cuda::std::array`, `pair` and `complex<float>`. It also takes `vector_type_t` and `has_vector_type_v`, in a kernel and on the host.

- **GB10:** gate 2823, twice the same, every bit. **Python:** the kernel and the host agree, and the vector types are as CUDA defines them (with `double3` and `longlong4`, and no `char16`).
- **Not here:** the traits of `__half`, `__nv_bfloat16` and the FP8 types, which need CCCL's half support behind cccl.h (EMU-CCCL-SMALL-FLOAT-01, #1471).
- **Control:** `-DFAULT_SWAP` swaps the words of `float4` and `int2`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a cuda_type_traits.cu` in this folder, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_type_traits_replay` holds the answers to gb10.txt, `libcudacxx_cuda_type_traits_faults` builds the program with each of -DFAULT_SWAP and requires that each misses them,
and `libcudacxx_cuda_type_traits_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
