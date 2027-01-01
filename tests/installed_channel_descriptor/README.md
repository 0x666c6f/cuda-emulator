# Installed CUDA channel descriptor semantics

This fixture is a standalone, CPU-only host consumer for the relocated
`cuda-emulator` package. It compares `cudaCreateChannelDesc` with the locally
installed CUDA 13.5 headers and runtime without initializing a device.

## Run

From the repository root, with Linux, GNU C++17, CMake, Make and Python 3:

```sh
python3 -B tests/installed_channel_descriptor/check.py "$(mktemp -d)/work" Release /usr/local/cuda-13.5
```

`Debug` is also accepted as the second argument. The optional third argument is
the local CUDA 13.5 root. When it is supplied, the driver compiles and runs the
same `consumer/replay.cpp` against that toolkit and requires its output to equal
the retained reference. Without the third argument, it uses only the frozen
transcript, so the check does not require CUDA to be installed.

The output directory must not already exist. Build and run logs are retained
under its `logs` subdirectory.

## Oracle and relocation

`consumer/cuda135.txt` contains 39 rows: signed, unsigned and float scalar and
vector descriptors, half descriptors, the unsupported generic `double`
descriptor, and mixed-width/zero/negative low-level descriptors. Its SHA-256 is
`0e366f3a20df2d4cdb2fb7de7f0f9b72fd09695797e1623fdf8c99a0fd2cb766`.
The driver checks every component width and channel kind in that contract.

The driver builds and installs the library in a temporary directory, moves the
installation to a path containing spaces, and removes the original source and
build trees. A separate CMake consumer uses only the moved package. Compiler
dependency files and link commands are checked to ensure that the consumer read
the moved `channel_descriptor.h` and linked the moved emulator archive.

## Negative controls

Each control copies the relocated installation, changes one pair of arguments
in the installed `channel_descriptor.h`, and builds a fresh consumer:

- **Width swap:** exchange the 8-bit and 16-bit unsigned arguments. The driver
  requires exactly 16 changed component fields across eight descriptor rows.
- **Kind swap:** exchange the signed and unsigned char channel kinds. The driver
  requires exactly eight changed channel-kind fields across eight rows.

Thus the controls test the actual installed header and consumer comparison,
not just a simulator or an unused source file.

All operations are host-only: no GPU is used and no kernel is launched. CTest runs the check without a toolkit, as
`installed_channel_descriptor` when `CUDA_EMULATOR_FIXTURES` is on, in the configuration of the build.
