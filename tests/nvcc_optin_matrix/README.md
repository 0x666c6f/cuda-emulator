# Opt-in header matrix (`CUDA_EMU_ENABLE_VECTORS` x `CUDA_EMU_ENABLE_HALF_CLASSES`)

`tests/nvcc_optin_matrix/check.py` (CTest `nvcc_optin_matrix`) installs the built package into a temporary prefix, checks package integrity via `tools/check_core.py --package`, and compiles 56 probes from a separate consumer directory with `-H` to confirm zero source-tree header includes:

- **2x2 flag matrix (13 probes):** default-off API 1 behavior, `CUDA_EMU_ENABLE_VECTORS` alone, `CUDA_EMU_ENABLE_HALF_CLASSES` alone (including `half + float` ambiguity), and both enabled together.
- **Include-order independence (35 probes):** 5 header include orders x 7 checks verifying default-off rejection, flag independence, and both-on compilation.
- **Explicit `<vector_types.h>` order contracts (3 probes):** `<vector_types.h>` without `HALF_CLASSES`, `<cuda_fp16.h>` before `<vector_types.h>` without `CUDA_EMU_ENABLE_VECTORS` rejected with the expected `#error`, and accepted with both flags enabled.
- **Internal macro no-leak control (1 probe):** verifies internal `CUDA_EMU_FN`/`T`/`T2`/`F` macros do not leak out of `<cuda_fp16.h>` / `<cuda_bf16.h>`.
- **`-include nvcc.h` probes (4 probes):** verifies default `nvcc.h` enables vectors while leaving `HALF_CLASSES` opt-in, both work together under `-DCUDA_EMU_ENABLE_HALF_CLASSES -include nvcc.h`, and including `cuda_builtins.h` before `nvcc.h` is rejected.

```sh
ctest --test-dir build -R '^nvcc_optin_matrix$' --output-on-failure
```
