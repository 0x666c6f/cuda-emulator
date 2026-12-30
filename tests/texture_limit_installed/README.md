# Texture sizes and reads at their limits, on an installed package

`check.py` installs the emulator, moves the package to another place, builds `limit_filter.cu`, `long_sides.cu` and `side_limits.cu`
of `tests/texture` there as a project of its own, and compares them with a GB10. No header may come from the source tree. It needs no GPU.

```sh
python3 -IB tests/texture_limit_installed/check.py BUILD_DIR [CONFIG]
python3 -IB tests/texture_limit_installed/check.py --prefix INSTALLED_PACKAGE
```

**The cases** are 40 textures: ten kinds, each with a long side of three texels and one texel below the longest that a GB10 takes, that side, and one more. `make` and `bind`
are the answers of the calls; `read` is 1,024 reads with a linear filter, two words each. See [what was measured](../texture/README.md#filtered-reads-at-the-longest-sides).

**The words of the GB10** are not in the tree. `limit_filter.cpp`, which has nothing of the emulator, works them out again: every line must have the digest of the capture,
and all 344,064 words the SHA-256 of what the GB10 wrote. Then each word of the package is compared with them.

**The older captures** are compared line by line too: 806 lines of `long_sides.txt`, with 558 of reads without a filter, and the answers for the 94 sizes of
`side_limits.txt`.

**What must be noticed.** The old rule cut every coordinate from 0 to 1 to 22 digits after the point on sides over 8,192. In the reference it changes 84 lines, those of the
seven kinds that have 23 digits, and 34,208 words of them. If a package has that rule, the check says so for each line. One limit
of 16,384 for every side, as the emulator had, refuses 27 of the 40 textures; of the 94 sizes it refuses 30 that a GB10 takes, and takes 8 that it refuses. One changed bit of a word is noticed too.
