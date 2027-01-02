# Installed host version-query null outputs

The relocated consumer calls cudaRuntimeGetVersion and cudaDriverGetVersion
with null output pointers, then with separately initialized outputs surrounded
by guard integers. The null calls have no output buffer. This CPU fixture checks
status 1 from the existing in-tree Runtime contract, sentinel preservation, and
guards around both successful writes.

The valid statuses and values come directly from the retained GB10 capture in
tests/runtime_api/gb10_golden.json. The reference measures valid calls only.
The fault control substitutes the Runtime version for the Driver version.

Run ctest --test-dir BUILD_DIR -R '^runtime_version_null_output_installed$'
after building with CUDA_EMULATOR_FIXTURES=ON.
