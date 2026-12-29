# Device error text on GB10

Link cuda_emulator::device_error_text to opt in and include
cuda_device_runtime_api.h. The target redirects the two CUDA symbols
at link time. While an emulator lane is running, it permits the known
GB10 inputs and reuses the original runtime string lookup. Host calls
continue to use that lookup across their full input range.

The checked-in GB10 records came from nonexclusive Spark A job 475
with CUDA 13.5.79 targeting sm_121a. Three captures per CUDA
default-stream mode were byte-identical across both modes. The TSV
records preserve bytes, lengths, and nullness for all 139 declared
statuses and four sampled unassigned values. Their shared SHA-256 is
9de339888ee4efcb290b476d111518b5c108589f405e53e0e01a23d8541f0f61.

The CPU fixture replays both stream-mode builds using the synchronous
emulator lane implementation. The host comparison verifies 16,384
values against the unwrapped host API and its original output digest
58dd05dfed45f1989ee00a12f1aab020a8f2105540b4f98281ac185eefd0ad19.
The control changes a single byte at device status 999 and is rejected.

The sampled codes are listed in fixtures/inputs.tsv. The other
16,241 representable inputs are listed in fixtures/uncaptured.tsv and
stop with a clear diagnostic if queried from a device lane. Querying
these status strings does not exercise how errors are produced.

To reproduce the reference, build gb10.cu with CUDA 13.5 for sm_121a
using -rdc=true and -Iemu/fixtures, once with --default-stream legacy and
once with --default-stream per-thread. Run the resulting binaries in a
GB10 gpuq allocation and compare standard output to the corresponding TSV.
