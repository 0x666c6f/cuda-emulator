# A scratch smaller than the expert ring

`a_scratch_smaller_than_the_ring_is_refused` in Sparkplug's `tests/expert_ring.rs` makes five calls: four with too little
room in `h`, which must fail with "room" in the message, and one with the ring's own room, which must pass. This check makes
the same five, in the same order on one runtime, through the entries of the unchanged `k06_experts.cu`. The inputs are
synthetic, made by the test's own formulas. It earns no device or consumer coverage credit.

```sh
python3 -IB tests/expert_ring_room/check.py "$SPARKPLUG_ROOT"
```

Linux, GNU C++17 with `_Float16`, Python 3. The Sparkplug files must be those of
`daa208b9142bcdd594e85aae89a371ba24d63e94`: [consumer.sha256](consumer.sha256) and the adapter's own list. It builds from
private copies, in seconds. Exit status: 0 pass, 1 fail, 2 a missing or wrong source. Not part of CTest, which has no
Sparkplug source.

| Call | Rows, room | Must return |
| --- | --- | --- |
| W25 prefill | 240, 9 | `SPK_E_INVALID`: `K07 ring: h has room for 90 slots, the ring needs 2304, …` |
| W25 prefill | 240, 231 | `SPK_OK`, after the ring and the reduction |
| W25 decode | 3, 2 | `SPK_E_INVALID`: `K07 ring: h has room for 20 slots, …` |
| W25 prefill | 3, 2 | the same |
| MXFP4 | 3, 2 | `SPK_E_INVALID`: `K08 mxfp4_moe: h has room for 2 of 3 rows` |

Status and full message are compared. A refused call must launch nothing and change no byte of the inputs, `h`, `y`, `out`,
the queues and the ring's state, or their guards. The accepted one may change `h`, `y` and `out` only.

`k06_experts.cu`, `k07_ring.cu` (through [k07_ring/ring.cpp](../k07_ring/ring.cpp)) and `k08_s2.cu` are compiled whole, so
`spk_s2_takes` and `spk_s2_experts` are the real ones. `k06_batch.cu` and the other K08 files are not here: a call that needs
one stops.

Six faults in private copies must change exactly the lines that `check.py` lists. Without the `chunk_rows` check of
`launch_experts`, the three W25 calls are accepted, the valid call takes other kernels than the ring, and the MXFP4 call is
refused for its record size, without "room". A `spk_s2_takes` that always says yes also loses that word.

## Limits

- **Rust:** the test itself, the backend, its error text and the call across the C boundary are not run.
- **`spk_s2_takes`:** only its answer for a plain MXFP4 tensor with `aux` 0, which is no.
- **The accepted pass:** complete and finite, not compared with a reference. [k07_ring](../k07_ring/README.md) does that.
- **Kernels a fault reaches:** other than the ring and the reduction, they are named and not run.
- **Device:** streams, graph capture and hardware are not here.
