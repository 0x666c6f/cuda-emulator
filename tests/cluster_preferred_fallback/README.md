# Preferred cluster fallback and incompatible-grid refusal fixture

CPU-first standalone fixture (`cluster_preferred_fallback`) and relocated installed-package consumer (`cluster_preferred_fallback_installed`) anchored to the retained GB10 preferred-cluster evidence in `tests/cluster/preferred.json`.

## Coverage
- **8 retained preferred-to-regular fallback launches (`status == 0`, `forms` all `r`):**
  - `preferred > 12` blocks (`13x1x1`, `14x1x1`, `16x1x1`, `24x1x1`, `32x1x1`, `8x4x1`, `24x1x1 allowed` with `12x1x1` regular) plus `preferred = 0x0x0`, verifying each launch falls back to its explicitly supported regular `cluster` geometry with exact reported geometry (`__clusterDim`, `__clusterIdx`, `__clusterRelativeBlockIdx`, `__clusterGridDimInClusters`, `__clusterSizeInBlocks`, `__clusterDimIsSpecified`), exact `__clusterRelativeBlockRank`, peer DSMEM membership hash, exact block/thread callback counts, and untouched leading/trailing sentinel guards.
- **4 retained incompatible-grid / non-multiple preferred refusals (`status == 912`):**
  - `grid 6x1x1, cluster 2x1x1, preferred 4x1x1`, `grid 4x4x1, cluster 1x1x1, preferred 1x3x1`, `grid 16x1x1, cluster 2x1x1, preferred 3x1x1`, and `grid 4x4x2, cluster 2x1x1, preferred 2x1x2`, confirming GB10 and the emulator refuse rather than silently falling back when the grid is incompatible with the preferred geometry, with `0` leaked callbacks and untouched guards/output slots.
- **Wrong-preference controls:**
  - `--wrong-preference-control` asserts `14x1x1` stayed active instead of falling back to `2x1x1` and must fail non-zero.
  - `installed.py` also mutates the retained `preferred.json` entry (`"forms": "rr"` -> `"forms": "PP"` for `28x1x1 / 14x1x1`) and confirms rejection.
