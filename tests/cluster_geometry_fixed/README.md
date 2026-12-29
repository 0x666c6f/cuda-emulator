# Cluster sizes of a kernel with `__cluster_dims__`

`cluster_geometry_fixed` launches a kernel with `__cluster_dims__(2, 1, 1)` and compares which launches run, how many blocks run and how large their cluster is.

- **17 launches held to a GB10**, 13 refused with status 912 and 4 that run:
  - 13 of [gb10.txt](gb10.txt) (sm_121, CUDA 13.5, two identical runs): with and without the cluster attribute, and with a preferred cluster dimension. The first row of the file is of a kernel without the qualifier; `tests/cluster/preferred.json` has that launch.
  - 4 of [tests/cluster_occupancy/gb10.txt](../cluster_occupancy/gb10.txt): an attribute of width 0, 1, 3 or 4 against the declared 2.
- **3 on the CPU only:** an empty grid, a grid larger than a device takes, and `__cluster_dims__(0, 1, 1)`.

A refused launch must run no block and give the expected message. Every row of the captures needs a launch and every launch a row.

Controls: each of the 17 is also compared with the opposite status, and one refusal is preceded by a block that ran. All 18 must be noticed.
