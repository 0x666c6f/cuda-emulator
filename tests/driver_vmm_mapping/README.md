# Retain a VMM allocation held by a mapping

A mapping keeps a VMM allocation alive after the last explicit handle reference
is released. On GB10, retaining the handle from an interior mapped address
returns the original handle value. The retained handle can query the allocation
properties and map a second alias. The new alias still reads byte 150 after the
first mapping and retained handle are released. Retaining through the unmapped
first address returns 1, while retaining through the second mapping succeeds.

Spark A gpuq gate 1357 captured two identical 149-byte transcripts with
CUDA 13.5.79. The unmodified base preserved the first mapping's data but
returned 1 at the first retain, preventing the dependent observations.
The installed CTest checks a separate expected transcript and compares
the unchanged probe's stdout byte for byte with the frozen capture.
