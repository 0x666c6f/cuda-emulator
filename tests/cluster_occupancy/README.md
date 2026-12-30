# GB10 cluster occupancy replay

This test exercises an isolated CPU validator for two empty, four-register
kernels. It adds no public runtime entry points. The active count is an
empirical fit for these one-dimensional launches on GB10. The four groups of
12 in the calculation describe the measured rounding of whole clusters, not
a hardware topology guarantee. Other kernels and devices are out of scope.

The reference is the CUDA 13.5 GB10 capture in `gb10.txt`. Build the same
source with `nvcc -std=c++17 -arch=sm_121a -x cu probe.cpp -o probe` and
compare its standard output on GB10 with the file. The CPU build only
needs C++17 and Python. Build the `cluster_occupancy_probe` CMake target
and run `ctest -R '^cluster_occupancy_replay$' --output-on-failure`.

Each query prints status, last error and output. Launch prints status and
last error, followed by synchronization status. Omitted width and mode are
encoded as -1. Mode -2 selects default scheduling (attribute 5). Modes 0
through 2 explicitly set attribute 17 and return invalid value on this
system. A failed query leaves its output unchanged. The replay repeats
the sweep with distinct initial outputs to check this.

A zero active count alone cannot predict launch status. Omitting width for
an unconstrained kernel succeeds. Nonportable widths 13 through 16 fail
at launch with error 912. At 49,153 bytes of dynamic shared memory both
queries return zero and launch fails with error 1. The negative control
lowers the placement limit from 12 to 11 and checks for exactly eight
changed rows, including the default scheduling control.
