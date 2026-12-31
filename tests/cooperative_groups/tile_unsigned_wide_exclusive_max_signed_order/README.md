# Unsigned ordering in adjacent exclusive maximum tiles

Both four-lane tiles compare operands across the sign bit. The last
operand in each tile exceeds the preceding unsigned maximum and is
excluded from the exclusive prefix. Each tile starts with a zero prefix.

The signed-order substitution changes ranks two and three in each tile.
The checker rejects those four substitutions independently and checks
both 768-byte streams, 24 inactive rows and 64 guard fields on three
schedules. Spark A GB10 gate 2125 captured both streams. The checker also independently substitutes each excluded final operand into its tile's last prefix.

```text
34979a2d3e9c77f71cb4b79a13173b13cb5de78631dbf96143407f5a51aa9163  gb10.bin
69c41416d3a18226b296d82e2fe49dd9005ef561077cced1e7ec2b9318ccf922  gb10-signed-order-control.bin
```
