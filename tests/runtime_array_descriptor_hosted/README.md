# The array descriptor layouts without a toolkit

`check.py` compiles the consumer of [installed_runtime_array_descriptor_layout](../installed_runtime_array_descriptor_layout/README.md) as it is,
in CTest, against the emulator after an install from this build and a move. Its 64 assertions hold the numbers of CUDA 13.5; that check compares
them with CUDA's own headers. The 16 assertions for `cudaResourceViewDesc` are taken from its `reference_gaps.cpp`.

Then one thing at a time is wrong, in a copy of the installed header or in one number of the consumer. The compiler has to refuse exactly the
assertions that this touches: a member at another place with the same size and types, members of another type, and two members swapped.
Nothing is run, and no GPU is needed.
