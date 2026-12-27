# vision::cells_as_rows

Manual CPU fixture for the Unfold call in the public Sparkplug consumer at
`daa208b9142bcdd594e85aae89a371ba24d63e94`. Run from the standalone emulator
root on little-endian Linux with Python 3.9+, Git and GNU C++17.

```sh
timeout 150s nice -n 15 python3 -B tests/vision_cells_as_rows/check.py "$SPARKPLUG_ROOT"
```

The consumer checkout must have the pinned HEAD and tree. The runner reads
nine Git blobs by commit and checks each SHA-256. It does not use consumer
working files. Source excerpts, objects and executables live only in a
temporary directory. This check needs no model or CUDA installation.

## Production path

All references below are relative to `crates/sparkplug-cuda/`.

- `tests/vision.rs:17–26,69–79,229–239` specifies the seed-6 input, guards,
  five geometries and exact equality. `src/vision.rs:180` binds the call.
- `include/sparkplug_vision.h:72–87` defines the ABI. The runner joins unchanged
  line ranges 14–17, 369–384, 389 and 437–447 of `kernels/vision.cu` to compile
  the includes, namespace, `k_vis_unfold` and `spk_v_unfold`. Other Vision
  operations are excluded. The local observer checks a single 256-thread
  launch with the expected grid and no shared payload before forwarding to
  the existing Sparkplug adapter. The ordinary emulator guard is registered.
- The scalar oracle visits source pixels, then channels, and scatters raw
  words into the corresponding cell. It takes the layout from the ABI and
  `src/vision/reference.rs:88–101`. The kernel gathers in output order.
  For each seed (1, 17, 103), compare every input and output byte including
  both 32-word guards on each buffer. Padding starts at 12345.5 and must
  become positive zero. No reference output is sent to the executable.

## Refusals and faults

Seven invalid calls cover null input, exact alias, empty rows, short stride,
excess columns, excess stride and the first rejected grid size. Each must
return SPK_E_INVALID with the expected diagnostic and no launch attempt or
buffer change. The observer prevents execution even if validation regresses.
The packet reader separately rejects truncated and overlong frames.

Three single-site mutations are compiled from independent temporary copies.
Each must match the full predicted faulty buffers on all three seeds.

| Mutation | Case (zero based) | First wrong word relative to y |
| --- | ---: | ---: |
| Force planar input | 3 | 1 |
| Skip padding writes | 0 | 588 |
| Permit one extra lane | 0 | 592 |

The last mutation is restricted to the first shape. It reads input word
196 and writes the first word of the allocated suffix guard. The original
kernel returns before that read. A crash or unrelated mismatch fails the test.

This is CPU evidence for the isolated production source with synthetic data.
It does not execute the Rust device test, compile the rest of the Vision
translation unit, establish device parity or award coverage.
