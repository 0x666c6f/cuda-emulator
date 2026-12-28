# Strict barrier controls (CPU only)

The normal CPU scheduler validates the source site and the actual rendezvous
generation for every block barrier and masked warp barrier. The default warp
mask is all 32 lanes. The caller must be in the supplied mask; each named lane
must arrive at that source site with that mask in that generation. Disjoint
groups and sequentially overlapping masks may complete independently: a group
with an unresolved dependency is not refused until no complete rendezvous can
advance it. Ordinary shuffles and operand exchanges remain full-warp and are
not memory fences.

The tests cover repeated full-mask and block rendezvous, disjoint half-warps
with different iteration counts, a sequentially overlapping group, a one-lane
mask, missing lanes, divergent sites, cyclic mask conflicts, mixed warp
instructions, unequal rendezvous counts, and calls outside a kernel. The
optional word-scratch checker only models whole-warp publication; it refuses a
warp combining partial-mask barriers and that check. The ordinary byte-race
checker must provide the mask-specific hook before allowing partial masks;
a legacy whole-warp checker refuses that combination.

The CPU fixture checks generation progress and reset on repeated full, partial and
block arrivals. Two negative cases corrupt a waiting fiber’s saved generation
while preserving the site and participants. Both must abort for generation mismatch.

The strict runtime leaves the ABI 2 Fiber and Block layouts unchanged.
Source compiled with the current headers records sites and generations. A
legacy direct unlabelled warp marker is refused; rebuild the callers. Old
unlabelled block arrivals cannot be treated as certified rendezvous either.

Repeated source sites are counted by observed rendezvous, rather than by a
source language loop induction variable. If lanes skip different logical
iterations but still arrive at the same source site, with identical masks and
the same number of observed rendezvous, the scheduler cannot identify which
source iteration each lane intended. A CPU PASS is evidence only for the
exercised paths and does not prove absence of all hardware data races,
memory-ordering bugs or block interleavings.
