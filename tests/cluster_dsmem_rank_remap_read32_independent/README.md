# Independent 32-bit shared-memory read remaps

All readers in each `2x2x2` cluster remap a static 32-bit payload
first to the X-flipped peer, then to the X/Y-flipped peer. The second
mapping consumes the first remote pointer and takes an absolute
cluster-local target rank. Distinct block and offset tags identify each
payload and both neighboring guards.

The first-hop control substitutes a Z flip and must preserve every
final read. The final-hop control substitutes an X/Z flip and must
preserve every intermediate read. Both controls verify the exact
alternate triplets before rejecting the changed payloads. The relocated
consumer replays all 96 block records from Spark A gate 1722. It
checks all 864 words and 96 mapping flags, including every payload and
guard at the unchanged hop in each control.

The reference contains only the unchanged BLOCK lines from the retained
GB10 log (raw SHA-256 `7f4ee200cd55c0bf07239336fbc7d71383f8b6f8b9f0dd80ba7e595bc5332197`).
