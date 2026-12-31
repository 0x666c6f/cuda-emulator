# Scalar FP16 results in wider destination registers

The scalar FP32 conversion writes its binary16 result into the low
halfword of a 32- or 64-bit register and clears the upper bits. The
matrix includes all four rounding modes and the supported combinations
of unit saturation, finite saturation, and ReLU.

Every column compares the full register. Removing either saturation
policy changes only its intended column. The binary64 lattice oracle
validates each word before freezing the native digests.
