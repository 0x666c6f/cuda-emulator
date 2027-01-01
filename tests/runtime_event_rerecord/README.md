# Installed event recording replay

The first-record and re-record sources and raw stdout are frozen from Spark A
GB10 gpuq gates 1213 and 1289, respectively. Each gate ran the same source with
legacy and per-thread default-stream headers. The test compiles those sources
against a relocated package and compares stdout byte for byte in each mode.

Gate 1289 recorded 600 while the new recording was pending, then 0 once it
completed. The separately built Debug and Release baseline at 0525af6 reported
0 on the pending row in both modes. The other rows, including the independent
completed event, agreed. Gate 1213 adds an unrecorded event and independently
observable progress on a second stream.

The CPU-only supersession control checks replacement of pending work with
completed work, completion of an older recording while the new one is held, and
an invalid re-record that leaves the latest successful recording intact.
Scope is work captured from same-stream host callbacks in the current CPU
execution model. Callback submission still executes inline.

The completion of host work is a done flag and a timestamp under a mutex, with a
condition variable that wakes the waiters, shared between the work and the
events that recorded it. `emu/runtime_core.cpp` uses only the headers that
`tools/check_core.py` allows there, so it has no `<future>` or `<optional>`.
