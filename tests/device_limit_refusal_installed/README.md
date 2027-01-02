# Installed CUDA runtime limit refusal replay

Run bash tests/device_limit_refusal_installed/installed.sh REPOSITORY CONFIG NEW_OUTPUT_DIRECTORY
after building the package in REPOSITORY/build-Debug or REPOSITORY/build-Release.
The installed host getter is called directly. The separate fixture-local
device reference replays only the measured GB10 selectors. Both legacy and
per-thread default-stream consumers use the relocated package.

Job 559 supplies six valid-selector controls. Job 692 supplies the sync-depth
refusal (215) on both surfaces. The host retained both initial outputs while
the device wrote SIZE_MAX, visible only from SIZE_MAX - 1. Job 704 supplies
per-block memory, with host status 1 and preserved outputs versus device
status 0 and value 48. Both jobs include pending launch count 2048 as a
positive control. The fault substitutes host output behavior for device
behavior and vice versa, changing exactly two rows and no statuses.

CUDA 13.5 documents cudaErrorUnsupportedLimit for sync depth on compute
capability 9.0 and higher. The getter documentation specifies no general
output-preservation rule on failure. The sentinel values above are measured
behavior. See the CUDA 13.5 Runtime API Device Management reference.

Selectors 7, 8, 9 and 11 on the host are measured too (captures/gpuq2281: GB10,
CUDA 13.5 runtime, both sentinels, legacy and per-thread builds, two identical
runs each): 7 (shared memory size) gives status 0 and 101376, 8 (CIG) status 0
and 0, 9 (CIG shared-memory fallback) status 215 with the output kept, 11
status 1 with the output kept. They replace the earlier CPU-only assumption of
status 1 for all four, which GB10 contradicts for 7, 8 and 9. All named
CUDA 13.5 selectors already have retained evidence with valid pointers.
Null pointers are outside this fixture.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).
