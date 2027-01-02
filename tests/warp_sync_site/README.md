# warp_sync_site

`emu::last_warp_sync_site()`, `emu::last_warp_sync_site(lane)`, `emu::last_warp_sync_mask()` and `emu::last_warp_sync_mask(lane)`: the `__syncwarp` that a lane of the calling warp passed last in its block, as the object of that place in the source, or null, and the mask it named, or 0. The scheduler records it when it lets the lane's group go on.

A key for lanes that does not depend on how the host compiler lays out the code: libcu++'s `lane_mask` grouped lanes by return addresses, which `-Os` and `-O3 -fno-inline` merge (#1326). So `check.cpp` is built three ways, `warp_sync_site_O0`, `warp_sync_site_Os` and `warp_sync_site_O3_noinline`, and must give the same answers in each:

- null before the first `__syncwarp` of a block, in each block;
- one site for all lanes after a full `__syncwarp`;
- after an `if` whose branches each have a `__syncwarp` with their own mask, the site of the branch, also read through the same non-inlined call at the end of both branches, and also read for another lane of the same group;
- the same site for each pass of a loop, and the same sites in each block;
- the lanes of a last warp of 8.

Five wrong uses must stop: a call outside a running lane and lane 32 for each, and a lane that the last warp lacks. The masks are checked with the sites: all lanes, each branch's own, 8 lanes, 0 before any. Synthetic CPU test: no claim about a device's order or time; sites are only compared with each other.
