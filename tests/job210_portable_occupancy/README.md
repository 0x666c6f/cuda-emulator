# Job 210 portable cluster occupancy boundary

The checked-in trace at tests/cluster_occupancy/gb10.txt is byte-identical
to the retained GB10 job 210 capture. This installed consumer uses the
existing model at tests/cluster_occupancy/model.h.

This standalone consumer selects portable widths 8 and 9 with
32 threads per block, two clusters' worth of grid blocks and zero
dynamic shared memory. Neither supplies attribute 17.

| Width | Grid blocks | Potential status / last error / output | Active status / last error / output | Launch status / last error | Sync |
|---:|---:|---|---|---|---:|
| 8 | 16 | 0 / 0 / 8 | 0 / 0 / 12 | 0 / 0 | 0 |
| 9 | 18 | 912 / 912 / -99 | 912 / 912 / -99 | 912 / 912 | 0 |

Status 912 is cudaErrorInvalidClusterSize. At width 9 both output
sentinels remain -99. The launch result comes from the existing CPU
occupancy model. The relocated runtime supplies last-error storage,
consumption and synchronization. This fixture does not dispatch
kernels or exercise public occupancy entry points.

The control passes width 4 only to the width-8 active query, keeping
the reported width and statuses intact. It returns 24 active
clusters instead of 12, matching the retained width-4 count.
The comparison requires exactly this single count mismatch.

## Run the installed consumer

Configure with BUILD_TESTING and CUDA_EMULATOR_FIXTURES enabled, then
build the package archives and run the test.

    cmake -S . -B build -DBUILD_TESTING=ON -DCUDA_EMULATOR_FIXTURES=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target cuda_emulator_sim cuda_emulator_races cuda_emulator_device_error_text
    ctest --test-dir build -R '^job210_portable_occupancy_installed$' --output-on-failure

Use a separate Debug build directory to verify that configuration.
