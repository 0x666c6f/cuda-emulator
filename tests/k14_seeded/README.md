# Three seeded K14 sampler tests

Use a little-endian Linux CPU, GNU C++17, Python 3.12 and Rust 1.85.1.
From the emulator root, point SPARKPLUG to a local git repository containing
daa208b9142bcdd594e85aae89a371ba24d63e94. Set --rustc to an absolute path
if rustc is outside PATH.

```sh
timeout -k 3s 300s nice -n 15 python3 -IBu tests/k14_seeded/check.py "$SPARKPLUG"
```

Only these sample.rs generators and their reach assertions run.

| Source lines | Seed | Cases | Calls to spk_k_sample_verify |
| --- | ---: | ---: | ---: |
| 260–296 candidate lists | 23 | 120 | 120 SAMPLE + VERIFY |
| 201–257 full logits | 5 | 260 | 260 SAMPLE with or without VERIFY |
| 371–468 sampled drafts | 77 | 400 | 400 each with ops 7, 1, 5 |

The driver imports only pins, compile switches and helpers from k14_weights.
No other ID or suite runs. All sources come from checked Git blobs. Rust
builds the exact data and scalar answers in a temporary directory, including
the original RowSampler used to seed drafts. The fixture supplies the
chain-only dispatch from reference/k14.rs, logical record storage, and Vec
for the verification path in place of SmallVec. Plain reference draws can
omit the inactive records because COUPLED is off. The pinned references
sample_bounded, coupled_bounded, Records and verify_commit supply the math.
The original host sample_logits assertions check the non-overflow reference
tokens. Every output byte is subsequently compared against the CPU launcher.

C++ sees one input at a time, never the answer. Compare tokens, flags and
all 512 control bytes with the checked pointer cleared like sample.rs:111.
Also compare the binary64 weights for all active scores at positive
temperature by evaluating the unchanged rel_logit and exp64 separately.
That diagnostic includes scores the kernel can skip. It does not expose
internal buffers or run the separate weights test. Check input immutability,
guards and scratch writes. Repeat only full logits with seeded block order,
since the other paths launch one block. The partition budget of 64 is synthetic.

Negative controls check truncated input, four one-bit output corruptions
and a private mutant build. Predict the entire wrong output for greedy
non-leading candidates, lost overflow and ignored draft records. Any
unexplained difference, timeout or unsupported instruction fails the run.
This tests synthetic inputs at the CPU launcher boundary, without the full
Rust backend, CUDA hardware, production workloads or a device parity claim.
