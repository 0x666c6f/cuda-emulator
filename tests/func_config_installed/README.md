# A kernel's configuration on the installed runtime

`program.cu` is the unchanged source of Spark A GPU gate 2300 (CUDA 13.5.79, driver 580.196.07, GB10). Built with
`nvcc -std=c++17 -arch=sm_121a` and run twice, it gave the 591 lines of `gb10.txt` both times (SHA-256
`27a620b1803e59cd1fc59aec35a9d452f55207fc3f31f4c6d8157c89bad06fc5`).
`replay.cpp` makes the same calls of its sections 2 to 6 on the installed emulator and prints the same lines. `installed.sh BUILD CONFIG SECTION`
installs the package, checks that the four C symbols are referenced, and compares one section with `gb10.txt`. It then runs `replay --wrong`, which passes
every value one higher and attributes 16 and 17 as the one below them. That section must then differ.

| Test | Lines | What a GB10 does |
|---|---|---|
| `func_cache_config_installed` | 9 | `cudaFuncSetCacheConfig` takes 0 to 3, refuses 4 and -1 with 1, a null function with 98 and an address that is no kernel with 400 |
| `func_shared_mem_config_installed` | 8 | `cudaFuncSetSharedMemConfig` takes 0 to 2, refuses 3 and -1 with 1; null and no kernel as above |
| `func_attribute_dynamic_shared_installed` | 29 | `MaxDynamicSharedMemorySize` takes 0 to 101,376 and reads back as set |
| `func_attribute_carveout_installed` | 29 | `PreferredSharedMemoryCarveout` takes -1 to 100 |
| `func_attribute_cluster_installed` | 116 | `ClusterDimMustBeSet` is refused for every value; `RequiredClusterWidth`, `Height` and `Depth` take any value from 0 |
| `func_attribute_policy_installed` | 58 | `NonPortableClusterSizeAllowed` takes every value, -2 too, and reads it back; `ClusterSchedulingPolicyPreference` takes 0 to 2 |
| `func_attribute_refused_installed` | 60 | `SharedMemoryMode` (16) and 17 are refused for every value; null 98, no kernel 400 |
| `func_config_last_error_installed` | 6 | `cudaGetLastError` keeps each refusal. A successful `cudaFuncSetAttribute` clears an earlier error; the cache and bank-size setters keep it. Launches still run |

`cudaFuncGetAttributes` reads `sharedMemoryMode` back as the dynamic shared memory limit on this GB10, and the emulator does the same. A kernel is a host entry that a launch can find
(`emu::bind_basic_launch`). The section 6 launches were `<<<>>>` with `cudaDeviceSynchronize` on the GB10 and are `cudaLaunchKernel` here.
Section 1 (the `WithFlags` occupancy queries) and the first two lines of section 5 wait for the installed occupancy entry points.

Run with `CUDA_EMULATOR_FIXTURES=ON`: `ctest -R '^func_.*_installed$'`.
