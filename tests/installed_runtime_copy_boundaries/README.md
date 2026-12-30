# Installed runtime copy boundaries

This standalone CPU-only check builds the library from a temporary copy, installs it, moves the install to a path containing spaces, and removes the disposable source, build, and original install prefix. A separate consumer uses `find_package(cuda_emulator)` and links `cuda_emulator::cuda_emulator` only against the moved install.

The consumer performs a 17-byte `cudaMemcpyHostToHost` between host arrays. It compares every destination and source byte against snapshots: the copied region must match the source, while leading and trailing destination guards and all source guards must remain unchanged. Four zero-count host-to-host calls cover null and non-null pointer combinations and must return `cudaSuccess` without writes. An invalid copy kind must return `cudaErrorInvalidMemcpyDirection` without writes.

The driver then runs the same consumer with `--one-byte-overcopy`. That mode requests 18 bytes but retains the 17-byte oracle. The control is accepted only when the consumer exits 1 with a mismatch at the first trailing destination guard byte. An API error, build failure, or accidental match is not a passing negative control.

The byte and error oracle follows the local CUDA 13.5 `cuda_runtime_api.h` contract for `cudaMemcpy`; the existing runtime test also records the invalid-kind expectation. A direct CUDA 13.5 runtime probe on the CPU-only host returned `cudaErrorNoDevice` (100) for each attempted call, so it is retained as evidence of that limitation rather than treated as a behavioral golden capture. No GPU is used by this check.

## Run

Linux, GNU C++17, CMake 3.16 or later, Make, and Python 3.8 or later are required. From the repository root, pass a new directory outside the source tree:

```sh
python3 -B tests/installed_runtime_copy_boundaries/check.py "$(mktemp -d)/work"
```

The work directory retains logs for every configure, build, install, run, and control step, plus `result.json`. This check is intentionally not registered in shared CMake files or CTest, so it is a manual acceptance check rather than a hosted-CI test.
