# Two host threads and one CUDA device

This isolated test models the last error for two persistent host threads.
It exercises device queries and one-block empty launches on a single GB10.
It adds no public runtime functions. A condition variable orders individual
calls and their two follow-up peeks, so the trace is reproducible and the
deliberately shared slot has no data race.

Each row contains the step number, thread, operation, argument, status,
output, first peek and second peek. Queries take a device ordinal and
return the compute capability major version or warp size. The invalid
attribute is cudaDevAttrMax. Output starts at -99. Launches take a block
width. Basic and extended launches record the API return code. Triple
chevron syntax has no return value, so its status is an extra peek.
Get returns the pending error and both subsequent peeks must be zero.

The first thread fails a device query before the second thread peeks.
Both later have different pending errors. Successful calls preserve them,
a new failure replaces the calling thread's error, and clearing one leaves
the other alone. The shared-slot control leaks the first error at step 01
and incorrectly clears the second thread's error at step 09.

Build the thread_last_error_probe target and run the thread_last_error
CTest. The CPU executable takes no reference file. Its --shared option
selects a single process-wide slot. For hardware reproduction, build the
same source with CUDA 13.5 from this directory and compare stdout on GB10
against gb10.txt. Three independent runs gave identical bytes.

    nvcc -std=c++17 -arch=sm_121a -Xcompiler=-pthread -x cu probe.cpp -o probe
