# Packed byte and halfword wrapping arithmetic

Packed addition and byte subtraction reduce each lane modulo its
width. Byte negation computes the additive inverse modulo 256,
including the signed minimum. Carries and borrows stay within a lane.

The frozen input patterns exercise every low halfword and vary the
upper halfword. The oracle compares every lane. Replacing addition
with subtraction and saturating the negative byte limit change only
the intended columns. NVCC and strict lowering reject the tested
unsigned byte negation and halfword subtraction.
