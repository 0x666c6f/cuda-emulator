# libcu++ in device code

libcu++ (`cuda/std/...` and `cuda/...`) is a library of headers, and a kernel that uses it needs it on the include path here too, behind the emulator's headers: `include/cccl` of a CUDA toolkit, or
`libcudacxx/include` of CCCL. The emulator changes two things in it. In `emu/include/cuda/std/__thread/threading_support.h` it is what a thread does that waits, see below. In
`emu/include/cuda/std/__cccl/compiler.h` it is a switch: libcu++ takes `__CUDA_ARCH__` for a sign that no host code is wanted, and
then `cuda/numeric`, `cuda/std/numeric`, `cuda/memory`, `cuda/mdspan`, `cuda/access_property` and `cuda/annotated_ptr` did not compile.

| Test | What | Needs libcu++ |
|---|---|---|
| `libcudacxx_header` | that switch, in either order of the headers, and the message where there is no libcu++ | no |
| `libcudacxx` | the 65 cases of `cases.h` with 65,536 inputs each, against a SHA-256 of the answers of a GB10 | yes |
| `libcudacxx_waits` and four more | what waits stops, and what need not wait goes through | yes |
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
- **A lane that waits for another one stops with a message**, in `barrier`, `latch`, `counting_semaphore` or `atomic::wait` alike: the lanes take turns, and the others do not run while one looks again and
  again. Calls that have nothing to wait for go through. Use the barriers of the emulator. `libcudacxx_waits` holds both.
- `cuda::memcpy_async` with a pipeline copies at once, so a kernel that reads the bytes before it waits is not found out. `emu::copy_async` finds that. With a `cuda::barrier` it does not compile.
- The shuffles and matches of `cuda/warp` are not there, and a kernel with them does not compile.
