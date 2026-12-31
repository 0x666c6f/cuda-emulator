# Two carries in an unsigned 64-bit inclusive sum tile

Two adjacent four-lane tiles independently scan unsigned 64-bit operands.
Tile zero carries out of its low word at ranks one and two, and retains
both upper-word increments at rank three. The second tile keeps the same
operands and results as gate 2049.

The control removes only the second increment from tile zero at ranks
two and three. The checker compares both 768-byte streams, 24 inactive
rows and 64 guards across three schedules and rejects each altered prefix
independently. Spark A GB10 gate 2070 captured both streams.

```text
2669a923f34c1020c8a6e539f64b7abbf016a00dbac034ced9297bfc5b94b016  gb10.bin
b1ac486907408f29544f176286713dde5e6c9484c22ee794c12ca9390511a5c5  gb10-drop-second-carry-control.bin
```
