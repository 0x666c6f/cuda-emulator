# Installed Runtime array descriptor layout

This standalone, CPU-only C++17 fixture audits public CUDA Runtime array
descriptor declarations. It compiles the same supported-layout source against
local CUDA 13.5 headers and a relocated `cuda_emulator` package. Both consumers
are compile-only: there is no device, GPU runtime, or consumer link step.

## Supported layout

`consumer/abi.cpp` contains 64 compile-time assertions for the 64-bit Linux host
ABI. They check:

- `cudaChannelFormatDesc`: size 20, alignment 4, and field offsets 0, 4, 8, 12,
  and 16; field types and the four channel-kind enumerators.
- Array and mipmapped-array handle types and resource-type values.
- `cudaResourceDesc`: size 144, alignment 8, `resType` at offset 0, the union at
  offset 8, and `flags` at offset 136.
- Array, mipmapped-array, linear, pitch-2D, and reserved union members, including
  the nested channel descriptor and pitch-2D `size_t` fields at offsets 16, 40,
  48, and 56.

The driver first verifies the CUDA 13.5 (`CUDA_VERSION` and `CUDART_VERSION`
13050) headers, then builds and installs a disposable copy of the library. It
moves the install prefix to a path containing spaces, deletes the original
source/build/install paths, and configures a separate external C++17 consumer
with `find_package`. Dependency and flag records are checked to ensure the
consumer read the relocated installed header and no original path remains.
The consumer is an object library, so a successful build is compile-only.

## Declaration-gap audit

The supported-layout pass is deliberately limited to the declarations that the
emulator actually defines. The driver records these CUDA 13.5 gaps rather than
repairing them or counting them as ABI matches:

- `cudaArraySparseProperties` and `cudaArrayMemoryRequirements` are absent.
- The emulator's `cudaChannelFormatKind` has 4 enumerators, while CUDA 13.5 has
  46; the 42 missing extended enumerators are listed in `result.json`.

`consumer/reference_gaps.cpp` is a CUDA-reference-only probe with 32 assertions
for the reference layouts of `cudaResourceViewDesc`,
`cudaArraySparseProperties`, and `cudaArrayMemoryRequirements`. The emulator has
the first since its texture objects take resource views, and CTest compares it,
see below. The other two are gap findings, not supported emulator layouts.

## Negative control and reproduction

The driver copies the relocated install to a private directory and changes only
the pitch-2D `width`, `height`, and `pitchInBytes` declarations from `size_t` to
`unsigned int`. The consumer must fail compilation with both `pitch 2D width
offset` and `pitch 2D width type` assertion failures. The expected CMake build
return code is nonzero (2 with GNU Make); the fixture requires the intended
assertion diagnostics so an unrelated error cannot pass. No source or installed
core header is modified by this control.

From the worktree root, run:

```sh
python3 -B tests/installed_runtime_array_descriptor_layout/check.py NEW_DIRECTORY
```

`NEW_DIRECTORY` must be new and outside the source tree. An optional second
argument selects `Debug` or `Release` (default `Release`); an optional third
argument selects a CUDA 13.5 root (default `/usr/local/cuda-13.5`). This check
needs CUDA's headers, so it is run by hand. CTest runs the consumer without them,
see [runtime_array_descriptor_hosted](../runtime_array_descriptor_hosted/README.md).
