# The installed square root and BF16 header

Builds the library alone, installs it, moves the install to a path with spaces and removes the source copy, the build
and the first prefix. Then a separate project includes `sqrt_bf16_rn.h` from the moved install, in two source files.
[host.cpp](consumer/host.cpp) has the header first and alone. [kernel.cpp](consumer/kernel.cpp) has it behind the
emulator and the PTX traps, and calls `emu::require_build()`.

## Run

Linux, GNU C++17, CMake 3.20 or later, Make and Python 3.9 or later, from the root of this repository. The directory
must not exist yet, and must be outside the repository:

```sh
nice -n 15 python3 -IB tests/installed_sqrt_bf16/check.py "$(mktemp -d)/work"
```

CTest runs it with `--build BUILD CONFIG`: the package is then that of the build, and the library is not built again. The directory keeps a log of each step and `result.json`.

## What is compared

- **Values:** [boundary.txt](boundary.txt) has the operands and the bits that must come back, written by hand. check.py works
  each one out again with exact integers and fractions; it shares no code with the header or with
  `tests/sqrt_bf16_rn`. The consumer never sees the results. It computes each case in four rounding modes of the host
  and in a grid of 32 threads to a block, where the neighbour stores the words. It is built in Release as C++17 and in Debug as C++20.
- **Package:** CMake must find it in the moved install, and no installed CMake file may name an old path.
- **Headers:** [headers.cmake](consumer/headers.cmake) holds each installed header to a SHA-256 when the consumer is configured. By the
  compiler's dependency files, every emulator header that was read is one of the moved install.
- **Library:** the link line has the archive of the moved install and no other library file. It reports API 1 and ABI 2.

## What must be refused

- the prefix that is gone;
- a missing header, also with the source tree on `CPLUS_INCLUDE_PATH`, where it would build;
- the source tree on `CPATH`, and a copy of the header on `-I`: both come before the installed headers;
- a header that rounds BF16 ties up, with the same version, API and ABI, and a header left over from an older install;
- headers of another ABI, and a library of another ABI behind the right headers.

Where the SHA-256 refuses a case, it runs again without that help, to see what else stops it.

## What a pass does not show

- `find_package` and `emu::require_build()` do not see a header that is missing or stale. The consumer here does.
- One compiler, generator and machine take part, and no system directory.
- The operands are boundaries. `tests/sqrt_bf16_rn` has the wide sweep.
