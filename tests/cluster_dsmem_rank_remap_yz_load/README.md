# Y/Z-transposed distributed shared-memory load

On each `2x2x2` cluster, off-diagonal Y/Z readers first flip X, then
swap Y and Z to remap the intermediate shared-memory pointer. The two
grids check 16 intermediate and 16 final payloads, 64 adjacent remote
guards, and 96 local words. Per-block and per-slot tags distinguish
both wrong peers and wrong offsets. Diagonal readers stay inactive.

A wrong-axis control swaps X and Y in the second remap. It checks every
alternate payload and its guards, then rejects eight wrong final
payloads in each grid. The installed test relocates the package before
running a downstream consumer. It compares all 64 block records from
Spark A gate 1660 across both modes, covering 576 words and 64 mapping
flags. The wrong-axis run must replay the exact alternate reads and
exit 1 with eight rejected final payloads per grid.

The reference contains only the unchanged BLOCK lines from the retained
GB10 log (raw SHA-256 `e2a687ff544e37697faac6768ecfb9b675349036e60b8581adae3bb47d251ff0`).
