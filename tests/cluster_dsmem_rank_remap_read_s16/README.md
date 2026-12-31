# Signed two-hop distributed shared-memory halfword load

The fixture uses the same rank routes as the unsigned replay. Both
remote pointers read a negative `int16_t` from byte offset two and
widen it to `int32_t`. Adjacent positive halfwords verify offsets and
remain unchanged. Local words are also checked.

The wrong-axis control verifies the exact signed alternate read and
rejects eight intended final payloads per grid. The zero-extension
control keeps the route and checks the exact unsigned widening of
each negative halfword before rejecting eight intermediate and eight
final values per grid. The relocated consumer checks all three modes.
The installed consumer replays all 96 block records from Spark A
gate 1713. This compares 864 values and 96 mapping flags across the
expected, wrong-axis and zero-extension modes, including exact
payloads and guards at both remote hops.

The reference contains only the unchanged BLOCK lines from the retained
GB10 log (raw SHA-256 `e6b678a882149d0503a1038b42f23f3604a28060f83ec77c1f353ce1aebdd324`).
