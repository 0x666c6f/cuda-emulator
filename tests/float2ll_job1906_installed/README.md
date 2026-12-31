# FP32 positive signaling NaN to signed int64 with round-down and FTZ

GB10 gate 1906 captured two inputs with plain and explicit flush-to-zero
round-down conversions. The positive signaling NaN `7f800001` returns the raw
signed-minimum word `8000000000000000`, and -1.25 rounds to -2 in both settings.

The installed replay checks all four round-down words and rejects the
nearest-even substitution for -1.25, which changes one FTZ word from -2 to -1.
The capture records the nearest-even FTZ column alongside the two round-down
columns.

Raw capture SHA-256 is `cfa5be9e1cbe45013c73a920aacc6b030982d30494c2feb317e5e93401082f5a`.
