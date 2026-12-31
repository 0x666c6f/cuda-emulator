# Installed Runtime library kernel enumeration

The unchanged CUDA 13.5 probe from GB10 gate 1396 loads two distinct libraries and compares the enumerated handles with name lookups, independent of order. It checks zero, one, two, and oversized capacity, preservation of unused slots and guards, and the measured null-library and null-output refusals.

Enable `CUDA_EMULATOR_FIXTURES` and run `ctest --test-dir BUILD_DIR -R '^runtime_library_enumerate_kernels_installed$' -V`.
