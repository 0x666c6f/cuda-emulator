# Installed Runtime copy-kind enum ABI

This standalone, CPU-only C++17 fixture audits the public `cudaMemcpyKind`
enum. It compares the declaration overlap and all five values with local CUDA
13.5, then compiles the identical assertion source against CUDA 13.5 and a
relocated `cuda_emulator` package. Both consumers are compile-only: there is no
device, GPU runtime, copy operation, or consumer link step. Copy behavior fixtures
remain separate.

## Assertions and overlap

`consumer/abi.cpp` contains 16 compile-time assertions. They check that the
type is an unscoped enum, its underlying type is `unsigned int`, its size and
alignment are four bytes, every enumerator has type `cudaMemcpyKind`, and the
values are:

| Enumerator | Value |
|---|---:|
| `cudaMemcpyHostToHost` | 0 |
| `cudaMemcpyHostToDevice` | 1 |
| `cudaMemcpyDeviceToHost` | 2 |
| `cudaMemcpyDeviceToDevice` | 3 |
| `cudaMemcpyDefault` | 4 |

The driver parses both enum declarations and records their overlap, missing or
extra names, and differing values. The nominal declarations must contain exactly
the same five names and values. The driver verifies the CUDA 13.5 (`CUDA_VERSION`
and `CUDART_VERSION` 13050) headers before compiling the reference object.

## Relocation and negative control

The driver builds and installs a disposable copy of the library, moves the
install prefix to a path containing spaces, and deletes the original
source/build/install paths. A separate external C++17 consumer uses
`find_package`; dependency and flag records ensure that it read the relocated
installed `driver_types.h` and retained no original library path.

The negative control copies the relocated install and swaps only the private
header copy's `cudaMemcpyHostToDevice` value from 1 to 2 and
`cudaMemcpyDeviceToHost` value from 2 to 1. The overlap audit must report exactly
those two differing values, and a fresh consumer build must fail with both the
`host to device value` and `device to host value` static assertions. An unrelated
compiler error cannot satisfy the control. No source or installed core header is
modified by this control.

From the worktree root, run:

```sh
python3 -B tests/installed_runtime_copy_kind_enum/check.py NEW_DIRECTORY
```

`NEW_DIRECTORY` must be new and outside the source tree. An optional second
argument selects `Debug` or `Release` (default `Release`); an optional third
argument selects a CUDA 13.5 root (default `/usr/local/cuda-13.5`). The check is
manual and is intentionally not registered with shared CMake files or CTest.
