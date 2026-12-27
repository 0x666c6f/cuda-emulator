# K09 after a commit before the last row

Manual CPU check of a chain of six factor records, which starts from a commit of the row before a window's last. The records and
the segments use the middle layout: room for seven records, segments over the gate weights and x.

```sh
python3 tests/k09_chain/check.py SPARKPLUG_GIT_REPOSITORY
python3 tests/k09_chain/check.py --expected     # the oracle's answer alone, with nothing built or launched
```

It exits with 0 or 1, and takes some twenty seconds. The kernel, `launch.cpp`, the pins and the scalar oracle are those of
[k09_gdp](../k09_gdp/README.md), unchanged. Shapes are those of Nano's mixer: 24 heads, key 128, value 64, d_model 3072. The ring has
nine entries, and no position is a multiple of 64.

| Step | Position | Rows | Starts from | Writes entries | Next commit |
| --- | --- | --- | --- | --- | --- |
| A | 130 | 8 | full state in 1 | 2 to 8, then 0 | row 6, in entry 8 |
| B | 137 | 6 | full state in 2, records in 3 to 8 | 0 to 5 | none |

Entry 0 holds the row that was not committed. B must not replay it, and writes over it. B also writes over the state that it starts
from and over three of the records that it replays.

- **The oracle comes first.** It follows both steps in FP64, through records and through full states, and gives the same answer.
  A digest of that answer, and of the wrong one below, was put in `check.py` before the kernel's first launch. Another C library may
  round differently: that gives a note, not a failure.
- **Two slots** take both steps, one with factor commit and one on full states, through `spk_launch` and `spk_launch_alone`. B runs on
  the ring bytes that A left. Outputs and gated reads must be the same bytes, and all states and records within 2e-6 of the oracle.
- **Every ring byte** outside what a row owns keeps its value.
- **The layout** is printed by a copy of the kernel: 7 records, segments over x, 96880 bytes.
- **One fault, with its answer predicted:** a copy replays the records of rows 2 to 7 in place of 1 to 6, so the row that was not
  committed too. It must fail against the right answer and match the wrong one predicted for it.
- **Refusals:** a ring of seven entries gives `NUMERIC_FAULT` and no write, and a ring of eight gives B's outputs. The comparison
  refuses an output one BF16 step off, a NaN, and one changed bit in a record that B only reads.

## Limits

- The gate weights are `k09_gdp`'s divided by 32. With the original ones some heads forget their state in one row, and a wrong
  replay does not show. Three heads still fade, so the predicted wrong answer is clear in row 0 of every head, and in 134 of
  the 144 heads and rows of B.
- One pair of steps: no random steps, no other early commit, and no missing wait between launches.
- `expf` and `log1pf` are the host's.

It runs no GPU. It shows no device parity and counts for no production coverage.
