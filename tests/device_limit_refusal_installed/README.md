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

The unassigned values 7, 8, 9 and 11 fit the enum's representable range. The
installed host getter returns 1 and preserves two sentinels for each. Those
eight checks are CPU-only. A follow-up GB10 capture can batch the four IDs
with both sentinels, both default-stream compilations, and selectors 3, 4
and 10 as controls. Record the status and final output independently on
host and device and keep device failures isolated by invocation. All named
CUDA 13.5 selectors already have retained evidence with valid pointers.
Null pointers are outside this fixture.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).
