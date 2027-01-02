# Interior shared-memory load after two peer mappings

Each block maps its own static shared-memory word to an interior peer of
opposite parity. It then maps that peer pointer to a different interior peer
of matching parity and reads the remapped word and its two neighbors. Host
tables specify the final rank independently of the kernel's selection. Each
rank and cluster has a distinct payload.

The existing peer mapping fixture checks the rank and round trip of a second
mapping. This case dereferences the second result on three noncubic grids.
The installed consumer checks 44 remapped payloads, 88 adjacent guards and
44 independent local values. In the wrong-peer control, the load uses the
first mapping while the rank checks still exercise both mappings. All 44
payload checks must fail while the guards remain valid.

This fixture establishes CPU acceptance. Exact GB10 verification for these
two-hop loads is pending.
