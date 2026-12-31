# Installed Driver external semaphore signal parameters ABI

This standalone, CPU-only fixture checks `CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS`
against the local CUDA 13.5 host headers. It compares size, alignment, every
field offset, and every field size. It makes no Driver calls and needs neither a
GPU nor a CUDA runtime library.

The checker compiles `abi_probe.c` as C11 and `abi_probe.cpp` as C++17. It checks
the outer parameters structure, the fence, NvSciSync, keyed-mutex, flags, and
reserved fields, including offsets within nested structures and unions. The
probes only print host layout information; there is no Driver round trip.

The runner installs to one prefix, renames it to `relocated-prefix`, verifies
that the original prefix is absent, and compiles both consumers only against the
relocated headers. Dependency files must name the relocated `cuda.h`.

A private-header control adds four bytes of padding before the outer `flags`
field. The checker requires both the `flags` and outer `reserved` offset
mismatches. An absent `CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS` declaration is
recorded as `RESULT: GAP` and exit status 1 without modifying the source or
relocated baseline header. With the declaration present and all checks
successful, the result is `RESULT: PASS` and exit status 0.

## Run

```sh
bash tests/installed_driver_external_semaphore_signal_abi/run.sh /path/to/cuda-emulator /path/to/new-results
```

The results directory must be new. The runner discovers
`/usr/local/cuda-13.5/targets/*/include`; set `CUDA13_INCLUDE` to select another
local CUDA 13.5 host include directory. It requires C11 and C++17 compilers,
CMake, Make, and Python 3.10 or later. The checker writes `result.json` with the
ABI reports, missing-declaration report, and control result.

On the 64-bit little-endian reference ABI:

| Type | Size | Alignment | Field offsets |
| --- | ---: | ---: | --- |
| `CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS` | 144 | 8 | `params=0`, `flags=72`, `reserved=76` |

The nested `params` structure is 72 bytes. `fence` and `fence.value` are at
offset 0; `nvSciSync`, `nvSciSync.fence`, and `nvSciSync.reserved` are at offset
8; `keyedMutex` and `keyedMutex.key` are at offset 16; and `params.reserved` is
at offset 24 and occupies 48 bytes (twelve 4-byte elements). The outer flags
field is 4 bytes, and the outer reserved array contains sixteen 4-byte elements.
