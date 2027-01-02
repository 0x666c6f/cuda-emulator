# Two carries in an unsigned 64-bit exclusive sum tile

Tile zero adds its first three operands to produce its last exclusive
prefix, carrying into the upper word at output ranks two and three.
The nonzero fourth operand is excluded. Two independent controls change
only the last prefix, one by losing the second carry and one by including
the fourth operand. The adjacent tile retains the gate 1993 results.

The checker compares all three 768-byte streams across three schedules,
including the 24 inactive rows and 64 guard fields. Spark A GB10 gate 2101 captured all three streams.

```text
e31122aecc37282158f70f1d53dff128b264a6cf67b0f282378fe8adabf35c4f  gb10.bin
3614cb692077b8a97602f19cbebc6d710d36422afc9e1f6cf932170708f3575f  gb10-drop-second-carry-control.bin
89a5ff3dadabeac2428f727378a00a67504f2e3a307cc315c61e0cd6df372d36  gb10-include-last-operand-control.bin
```
