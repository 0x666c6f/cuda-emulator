# At the edges of smaller mipmap levels

Where the border begins, to a step of FP32: [edges.cu](edges.cu) reads each mipmap level a few steps around the ends of a side, a whole side away from them, and around the
edges between its texels, without a filter and with normalized coordinates. `gb10.txt` has 256 lines of 1,024 reads from a GB10 (`sm_121a`, CUDA 13.5), the same in two
runs: 16 sides from 2 to 16,384 texels, along a line, both axes of a plane and the depth of a volume, with wrap, clamp, mirror and border. 7 of 8 reads go to a smaller
level. Two more captures with other seeds (`-DEDGE_SEED=90210u` and `5551212u`) had no differences either.

The other captures have such places on the first level only: on smaller levels nearly all of their coordinates are at an edge or far from it.

- The rule of the first level holds for all: a coordinate is cut to 21 digits after the point, and then counts in texels of the level that is read. How many digits are kept
  goes by the size of that level and not of the first: 22 on a side over 8,192, and in a depth over 2,300.
- So the last number under 1 is the last texel on every level, and 1 is the border. A number under 0 is the border too, however small, but a subnormal is 0.

Each texel tells its level and place, and the border has numbers of its own. Of the reads of smaller levels with the address mode border, 26,772 give the border, and 16,797
the first or last texel.

[check.py](check.py) also wants wrong reads to be noticed: clamp in place of each other address mode (all 192 lines), and a level less or more (all 256).
[installed.py](installed.py) does the same with an emulator that is installed and moved.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_mip_edges/edges.cu -o edges && ./edges > gb10.txt
```
