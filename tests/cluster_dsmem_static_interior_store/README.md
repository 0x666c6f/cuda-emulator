# Static distributed shared-memory stores to interior ranks

In each cluster, interior blocks send two words to the next interior rank.
After a cluster barrier, every block reads back its local static shared
memory. The host checks all 352 words across 44 blocks, including the 64
replaced words, six unchanged neighbors per block, and both endpoint inboxes
in each cluster.

The wrong-rank control reverses the write ring. It keeps one writer per
destination and must change all 64 destination words while preserving the
288 untouched words. The installed test moves the package and consumer before
running both cases.

This is CPU acceptance for the three noncubic grids used by the frozen
interior-load fixture. The retained load and endpoint-store captures establish
related behavior. Exact GB10 evidence for this interior store pattern is pending.
