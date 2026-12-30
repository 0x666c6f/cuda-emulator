# FP32 negative signaling NaN to uint64 with round-up and explicit FTZ

GB10 gate 1682 captured `ff800001` and `ff800000` through plain and explicit
flush-to-zero round-up conversions. The signaling NaN returns
`8000000000000000` and negative infinity returns zero in both settings.
The relocated test checks all four words. Replacing the NaN with negative
infinity only for the FTZ conversion must produce one mismatch.

Raw capture SHA-256 is `d7c37039695b9c4e54186cf5e1eb07601c329a640bf255c9e0ec95cecf096fec`.
