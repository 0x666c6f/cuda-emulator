# libcu++ in device code

libcu++ (`cuda/std/...` and `cuda/...`) is a library of headers, and a kernel that uses it needs it on the include path here too, behind the emulator's headers: `include/cccl` of a CUDA toolkit, or
`libcudacxx/include` of CCCL. The emulator replaces nothing in it but one switch, in `emu/include/cuda/std/__cccl/compiler.h`: libcu++ takes `__CUDA_ARCH__` for a sign that no host code is wanted, and
then `cuda/numeric`, `cuda/std/numeric`, `cuda/memory`, `cuda/mdspan`, `cuda/access_property` and `cuda/annotated_ptr` did not compile.

| Test | What | Needs libcu++ |
|---|---|---|
| `libcudacxx_header` | that switch, in either order of the headers, and the message where there is no libcu++ | no |
| `libcudacxx` | the 65 cases of `cases.h` with 65,536 inputs each, against a SHA-256 of the answers of a GB10 | yes |
| `libcudacxx_compile` | every public header compiles | yes |

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda/include/cccl && cmake --build build --target libcudacxx
ctest --test-dir build -R '^libcudacxx' --output-on-failure --no-tests=error
```

The digests are of the libcu++ of CUDA 13.5. **The hosted CPU workflow has no libcu++, and runs the first test alone.**

```sh
nvcc -std=c++17 -w -O3 -fmad=false -arch=sm_121a tests/libcudacxx/device.cu -o gpu
./gpu > answers && python3 -IB tests/libcudacxx/check.py --freeze answers > tests/libcudacxx/golden.txt
```

## Where a GPU does something else

- The functions of `<cuda/std/cmath>` that a GPU approximates, such as `exp` and `sin`, are those of the host's C library here. The cases have only those with one right answer.
- `cuda::add_overflow<int>(u, i)` with an unsigned `u` and a negative `i`: where the sum does not fit, the GPU says that it does, for 4,317 of the 65,536 inputs. An example is 0xA9320579 + (-0x0AC54493).
  Both answers are from the same libcu++, which has one path for the GPU and one for the host. The one here is right, and a kernel that passes here can go wrong on the GPU.
- `cuda::std::barrier`, `latch` and `counting_semaphore` compile, but a thread that waits in one does not let the others run, so **a kernel that waits there does not end**. Use the barriers of the emulator.
- `cuda::memcpy_async` with a pipeline copies at once, so a kernel that reads the bytes before it waits is not found out. `emu::copy_async` finds that. With a `cuda::barrier` it does not compile.
- The shuffles and matches of `cuda/warp` are not there, and a kernel with them does not compile.
