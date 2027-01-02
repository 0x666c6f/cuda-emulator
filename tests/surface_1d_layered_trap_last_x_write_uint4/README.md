# Last-X 1D layered Trap writes

Spark A gate 1734 captured two uint4 Trap writes at byte X=32 in a
three-column, three-layer surface. Each case starts with the same
144-byte seed. The first targets layer 2 at backing byte 128 and the
second targets layer 1 at backing byte 80. The records in backing.hex
are the raw snapshots in gate order, encoded as hex.

The installed CTest relocates the package before linking the consumer.
It checks each write against all 144 hardware bytes, rejects the other
layer's record as a substitution, and checks both CPU guards with
independent corruptions.

The capture takes the decoded bytes from before.hex on stdin and
emits the two backing records on stdout. Build capture.cu with CUDA
13.5 for sm_121a and run it through gpuq on Spark A.
