# 16-byte negative-layer Zero write

The CUDA 13.5 probe was built for sm_121a and run on GB10 in gate 1425.
It records the entire 3 × 2 × 3 layered surface after each test case.
All cases use X=16 bytes and Y=1. The baseline writes bytes 64–79 in
layer 0. The layer -1 Zero write leaves all 288 bytes unchanged. The
valid layer 1 control changes only bytes 160–175.

CTest installs and relocates the package before building its consumer.
The consumer checks the full backing array and both unpadded 96-byte
guards. The checker rejects substitution of the layer 1 control for the
Zero output and checks deliberate faults in each guard independently.
The prefix fault targets the first byte an unchecked layer -1 write
would reach.
