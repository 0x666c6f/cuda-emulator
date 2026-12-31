# The mathematical functions of libcu++ in a kernel

`cuda::std::exp` and its like call `__builtin_expf`. nvcc makes that CUDA's `expf`, g++ the C library's. Behind `cccl.h`, [prologue.h](../../emu/include/cuda/std/__cccl/prologue.h) gives the code of libcu++ the functions of
[libcu_math.h](../../emu/include/cuda/std/__cccl/libcu_math.h) for these builtins: in a kernel those of `device_math.h`, on the host and in a constant expression the builtin. No header of libcu++ is changed.

[math.cu](math.cu) runs 141 functions over 65,536 inputs each: all pairs of 64 special words, then any bits, numbers near 1, and quarters up to 250. Of the 83 for `float` and `complex<float>`, 4 had a GB10's answers before.

| Functions | Number | Held to a GB10 |
|---|---:|---|
| `<cuda/std/cmath>` for `float` | 56 | every bit, also with `-ftz=true` |
| `complex<float>`, `hypot` of three numbers, `lerp` | 27 | every bit but those of NaNs, for inputs without one. Not with `-ftz=true` |
| `<cuda/std/cmath>` for `double`: rounding, `logb`, `ilogb`, `ldexp`, `scalbn`, `scalbln`, `frexp`, `modf` | 17 | every bit |
| for `double`: `sqrt`, `fabs`, `abs`, `fmod`, `remainder`, `fdim`, `fmax`, `fmin`, `nextafter`, `copysign`, `fma`, `hypot` of three numbers, `lerp` | 13 | every bit but those of NaNs, for inputs without one |
| the others for `double` | 28 | **not held.** They still have the values of the host's C library. `HOST` in [check.py](check.py) names them |

The second row has code of libcu++'s own, whose `-x` and `a * b` the host's compiler makes. A GB10 gives 7FFFFFFF for such a NaN, the host another one, and with `-ftz=true` the host keeps subnormal numbers.

| Test | What it does |
|---|---|
| `libcudacxx_cmath_header` | The 104 functions that hand on to one builtin, with [stand_in/](stand_in/cuda/std/cmath) in the place of libcu++. It needs no toolkit. libcu++ itself gives the same digests |
| `libcudacxx_cmath_faults` | Four changes of the emulator that must show: `expf` of the host, the sequences of CUDA 13.0 (`expm1` and `erf` alone miss), the host's functions in kernels, and the GB10's on the host |
| `libcudacxx_cmath_installed` | The first test with the package of the build, moved after its installation |
| `libcudacxx_cmath_replay` | All 141 with libcu++ itself: a toolkit's `include/cccl` in `CUDA_EMULATOR_LIBCUDACXX`, or, with `CUDA_EMULATOR_FIXTURES`, the archive in [tests/cccl_headers](../cccl_headers) |

One GB10 (`sm_121a`, CUDA 13.5) gave [gb10.txt](gb10.txt), twice the same:

```sh
nvcc -O3 -std=c++17 -fmad=false -arch=sm_121a math.cu -o math && ./math              # the lines of keep
nvcc -O3 -std=c++17 -fmad=false -ftz=true -arch=sm_121a math.cu -o math && ./math    # those of ftz
```

`-fmad=false` has no part in CUDA's functions. Without it nvcc makes one rounding of a product and a sum in libcu++'s own code, and then ten functions of the second row have other last bits:
`hypot`, `lerp`, `norm`, division, `asin`, `acos`, `atan`, `asinh`, `acosh` and `atanh`. The emulator [rounds twice](../../docs/CCCL.md).

Not here: `nexttoward`, `long double`, `__half` and `__nv_bfloat16`, and libcu++ without `cccl.h`, which has the host's values.
