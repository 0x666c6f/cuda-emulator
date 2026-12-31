# Installed cudaGetDeviceCount null-output refusal

The relocated consumer calls the public API with a null output and then with
a valid pointer initialized to -1. It checks refusal status 1 from the existing
CPU Runtime contract and compares the valid status and count directly with
the retained single-device GB10 record in tests/runtime_api/gb10_golden.json.
The retained capture measures the valid call only. The fault control replaces
the refusal status with success in the observed row and checks that it differs.

Run ctest --test-dir BUILD_DIR -R '^device_count_null_installed$' after building
the package with CUDA_EMULATOR_FIXTURES=ON.
