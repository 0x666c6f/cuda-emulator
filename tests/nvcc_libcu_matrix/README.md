# Installed `nvcc.h` + libcu++ include-order matrix

`tests/nvcc_libcu_matrix/check.py` (CTest `nvcc_libcu_matrix`, enabled when `CUDA_EMULATOR_LIBCUDACXX` is configured) installs `cuda_emulator` into a temporary prefix, runs `tools/check_core.py --package`, and compiles 48 probes from a separate consumer directory with `-H` asserting zero source-tree includes.

## What the narrow `CUDA_EMU_NVCC` shims fix

`emu/include/nv/target` and `emu/include/cuda/std/__cccl/compiler.h` temporarily hide `__CUDACC__` / `__NVCC__` (and enable `_CCCL_HOST_COMPILATION()`) strictly when `CUDA_EMU_NVCC` is defined (`-include nvcc.h`). Non-`nvcc.h` builds are left untouched.

| Header | `nvcc_before` (`-include nvcc.h`) | `nvcc_after` (`<header>` then `"nvcc.h"`) | `no_nvcc` control (`cuda_builtins.h` + `<header>`) |
|---|---|---|---|
| `<cuda/std/numeric>` | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) | **FAIL** (4/4 pinned: `'__add_overflow_host' is not a member of 'cuda'`) |
| `<cuda/std/bit>` | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) |
| `<cuda/std/atomic>` | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) |
| `<cuda/warp>` | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) | **PASS** (4/4 opt-ins) |

- **44/48 PASS:** all 16 `nvcc_before` probes (previously failing on `::__isGlobal` / `::__cvta_generic_to_global`), all 16 `nvcc_after` probes, and all 12 `no_nvcc` controls for `bit`, `atomic`, and `warp`.
- **4/48 pinned FAIL:** standalone `no_nvcc` `<cuda/std/numeric>` (`'__add_overflow_host' is not a member of 'cuda'`), which requires non-`nvcc.h` `_CCCL_HOST_COMPILATION() 1`.

```sh
cmake -S . -B build -DCUDA_EMULATOR_LIBCUDACXX=/usr/local/cuda-13.5/include/cccl
ctest --test-dir build -R '^nvcc_libcu_matrix$' --output-on-failure
```
