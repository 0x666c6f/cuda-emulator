# Lane-local and same-CTA shared pointer provenance

The running lane's C++ stack is the emulator's natural representation of
CUDA local storage. Before this change, the four predicates in this fixture
required a synthetic local binding to classify those pointers. Now
`isspacep.local` returns true for a pointer in the running lane's stack and
`isspacep.shared`, `isspacep.shared::cta` and `isspacep.shared::cluster` return
false. Explicit bindings are checked first. Unknown addresses still fail
closed. A pointer to another lane's stack answers as on a GB10: local, and
no shared space (main's tests/address_lanes holds that GB10 capture);
[lanes.cu](lanes.cu) checks it for these four predicates in three lane orders.

CUDA 13.5.79 on Spark A compiled and executed the fixture twice for
`sm_121a` in nonexclusive gpuq gate 1284. Both outputs matched all 1,536 raw
bytes. Per observed lane the record contains six address panels with four
predicate words each. The same-CTA controls include the last byte of a
shared subarray and a neighboring lane's shared subarray. These controls
do not assert peer-CTA cluster behavior. See the [form map](per_form_map.json)
and [PTX predicate description](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-isspacep).

The independent truth table expects only the local predicate on the
current lane's stack and all three shared predicates on valid same-CTA
shared addresses. Two wrong-source controls interchange local and shared
pointers and must change only the predicted panel. Two unsupported
subqualifiers are rejected by ptxas and the translator. A runtime control
uses an unknown numeric address in the emulator, which must stop with a
diagnostic; a foreign lane's live stack address must answer without one.
These controls are separate from the GB10 cases.

To recapture through gpuq on Spark A, compile `run.cu` with
`/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2`, execute twice,
and compare both outputs with `gb10_golden.bin`. Replay with
`ctest --test-dir <build> -R '^inline_ptx_isspacep_provenance$' --output-on-failure`.
