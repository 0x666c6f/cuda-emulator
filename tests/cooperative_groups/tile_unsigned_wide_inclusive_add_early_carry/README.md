# Early carry in adjacent unsigned 64-bit inclusive sum tiles

The first four-lane tile carries into the upper word at rank one and
retains that increment at ranks two and three. The second tile first
carries at rank two and retains that increment at rank three.

Spark A GB10 gate 2049 captured all three 768-byte streams. The replay
compares every byte, including 24 inactive rows and 64 guards, on three
schedules. It independently rejects replacement of either tile start
with zero and each of the four combined-tile prefixes.

```text
bdc4ceb6e4f6bdaa31326d9c9f73101be66c52e1339975c9be7587d140338415  gb10.bin
cca74011523ae14ed07792831b4a0bbe1f7032f447c447a9b1b8a1bd36cc440d  gb10-zero-tile-start-control.bin
38b8c8f576d31177f568d726ed3de864a644478c21b03f06c71b1b34aa04ef57  gb10-cross-tile-control.bin
```
