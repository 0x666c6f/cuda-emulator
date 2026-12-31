# Install, move, import

Builds the library alone, installs it, moves the install to a path with spaces and removes the source copy, the
build and the first prefix. Then a separate project with two kernel files uses the moved install. It has
`find_package(cuda_emulator)` and `cuda_emulator::cuda_emulator`, and no other path or flag.

## Run

Linux, GNU C++17, CMake 3.20 or later, Make and Python 3.8 or later, from the root of this repository. The
directory must not exist yet:

```sh
nice -n 15 python3 -B tests/relocated_import/check.py "$(mktemp -d)/work"
```

CTest runs it with `--build BUILD CONFIG`: the package is then that of the build, and the library is not built again. The directory keeps a log of each step.

## What is compared

- **Package:** CMake must find the package in the moved install. Its `find_package` call
  leaves out the package registries, the environment and the system paths. The installed CMake files must not name an
  old path.
- **Headers:** by the compiler's dependency files, both kernel files read the emulator headers from the moved
  install. Any file outside the project, those headers and `/usr` is a failure.
- **Library:** the link line has the archive of the moved install and no other library file.
- **Build:** each kernel file calls `emu::require_build()` before its own launch.
- **Bytes:** two launches of 2 blocks of 32 threads change one arena of 1,024 bytes. The first reverses the 32 words
  of each block through shared memory, the second swaps neighbours by a shuffle. The input is the byte values 0
  to 255. [check.py](check.py) has the result as byte ranges and compares every byte, with the input and four guards of 64.
- **Control:** the same project and options with the first prefix, which is gone. CMake must stop because it finds
  no package.

## What a pass does not show

- No fault damages a byte or a guard, and neither kernel file is built with another layout. `reject_other_layout`
  in CTest covers a refused build.
- The package is not installed into a system directory, and only one compiler and generator take part.
- The two kernels are written for this check. They say nothing about another kernel.
