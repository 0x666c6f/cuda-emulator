# Saturating byte conversions across register widths

Eleven CUDA numeric-header forms read the low byte of a word register,
write a signed or unsigned byte into a word register, or do both.
Signed byte results sign-extend. Unsigned byte results zero-extend.
The unsigned halfword destination and all existing exact-width forms
retain their instruction-width behavior.

The native corpus covers every low-halfword encoding, varying upper
bits, signed and unsigned 64-bit inputs, and explicit saturation edges.
The integer oracle checks full outputs before digest generation.
Changing signedness in two columns detects the planted faults.
