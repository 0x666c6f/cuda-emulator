# `make_float4` and `__noinline__`

Two names of CUDA that kernels use and that are off by default. `kernel_names` runs a kernel with both: 768 fields bit for bit, with NaNs, zeros and subnormals, and five functions
with the qualifier in the places where a declaration can have it.

`kernel_names_switches` compiles small sources. Without a switch its name is not there, and a caller's own definition stays. Each switch gives one name. A function with
`__noinline__` is still a function at `-O3`, and a macro that is empty is noticed.

`__noinline__` is a macro. GCC's C++ library writes `__attribute__((__noinline__))`, which does not compile behind it. So include such headers before `cuda_builtins.h`.

```sh
cmake -S . -B build && cmake --build build --target kernel_names
ctest --test-dir build -R '^kernel_names' --output-on-failure --no-tests=error
```
