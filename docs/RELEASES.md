# Releases

Nothing has been released. This is the plan.

## Numbers

| Number | Where | When it changes |
|---|---|---|
| Package version | `CMakeLists.txt`, and the tag `v0.1.0` | Third part: a fix that changes neither API nor ABI. Second part: any new name, or a new API or ABI number. |
| API | `emu/api.h` | A name is removed, or has another type or meaning. |
| ABI | `emu/api.h` | The memory shared by a caller and the library changes. |

`find_package(cuda_emulator 0.2)` accepts every 0.2 version and no 0.3. A consumer pins the commit, not just
the version.

## Before a tag

1. The CPU workflow passes on that commit, on x86-64 and Arm, in Release and Debug.
2. Someone other than the author reviews the commit.
3. The owner signs the tag.

A release has source only. A library is built with the compiler of its caller.

## Planned versions

| Version | Content |
|---|---|
| 0.1.0 | The core as it is, the CMake package, the API and ABI numbers, the CPU workflow |
| 0.2.0, ABI 2 | Threads of a block that wait at different barriers stop the process. [`__fdiv_rn`](INTEGRATION_FDIV_RN.md) divides two FP32 values and rounds to nearest, with ties to even. Device parity recorded on RTX 4060 Ti (`sm_89`) in `tests/sm89_parity/`. |
| 0.3.0, ABI 3 | `__shfl_sync`, `atomicAdd`, `make_uint4`, and blocks that take turns, each with tests that must fail |
