# Interior shared-memory store after two peer mappings

Each interior block first maps its inbox address two ranks backward in the
interior ring. It then remaps that peer pointer to the next interior rank
after the original writer, and stores two rank-specific words. This tests a
store through the second mapping. The host checks both peer address queries
and verifies the expected predecessor's words, six adjacent words per block,
and the two inbox words at each endpoint.

The first-peer control sends both words to the first mapped peer. Both
routes are permutations, so each destination has one writer in either case.
The installed test requires all 64 destination words to fail against the
normal route, with the 288 untouched words still intact. It validates the
moved package and runs both cases from a relocated consumer.

This fixture establishes CPU acceptance on the three noncubic grids. Exact
GB10 verification of the two-hop store is pending.
