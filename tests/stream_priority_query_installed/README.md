# Installed Runtime stream-priority query

The relocated C++17 consumer requests priority -999 on a non-blocking stream,
then queries it through public cudaStreamGetPriority. CUDA 13.5 documents that
the query returns the clamped priority through an int pointer. The retained GB10
capture supplies the exact priority, -5. The fixture checks success separately
and compares the bytes on both sides of the output. The capture records the
priority value and the fixture supplies the CPU status and guard checks.

The fault control substitutes the unclamped request, -999, in the observed row.
Run ctest --test-dir BUILD_DIR -R '^stream_priority_query_installed$' after building
with CUDA_EMULATOR_FIXTURES=ON.
