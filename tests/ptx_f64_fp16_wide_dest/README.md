# FP64 to FP16 in wider output registers

The eight scalar conversions write a zero-extended binary16 word when
the destination uses a 32- or 64-bit bit register. The matrix covers all
four rounding modes with and without unit saturation.

The frozen GB10 panels include FP16 values and their adjacent binary64
midpoints, plus FP64 boundary and NaN cases. The checker compares the full
output register. The independent lattice oracle verifies rounding and
NaN payloads. Wrong rounding and missing saturation each change their
intended column only.
