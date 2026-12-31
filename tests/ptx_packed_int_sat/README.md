# Packed saturating integer arithmetic

Each byte or halfword independently clamps a sum or difference to its
signed or unsigned range. This covers the four packed additions and
two byte subtractions used in the CUDA 13.5.1 numeric header.

The frozen GB10 panels cover 65,536 operand pairs. An integer oracle
checks every output lane. Rotating the signed addition operand and
replacing unsigned subtraction with addition alter only the intended
columns. The native assembler and strict lowering reject the tested
halfword subtraction and rounding modifier.
