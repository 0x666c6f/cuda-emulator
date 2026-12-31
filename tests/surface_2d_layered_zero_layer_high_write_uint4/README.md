# GB10 replay of a 16-byte one-past-layer Zero write

Spark A gate 1406 captured all 288 bytes of a 3×2×3 layered surface at X=16 bytes and Y=1. The baseline writes at layer 2. A Zero write to layer 3 leaves all bytes intact. The wrong-layer control writes to layer 1 and preserves the baseline in layer 2. The capture source was compiled for `sm_121a` with CUDA 13.5 and executed through the nonexclusive GPU gate.

Run `surface_2d_layered_zero_layer_high_write_uint4_installed` via CTest. It moves the installed package before building the consumer, then compares every backing byte and rejects substitution of the valid wrong-layer output for the layer-3 output. Separate CPU checks corrupt each of the two unpadded 96-byte guards and require rejection. The suffix fault is at the byte a raw layer-3 write would reach.
