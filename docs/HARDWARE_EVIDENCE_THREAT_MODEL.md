# Hardware Validation Evidence — Threat Model

This document states **what the hardware evidence protocol proves**, **what it does not prove**, and its exact enforcement boundaries in `tools/hw_evidence_verify.py` and `.github/workflows/hardware-evidence.yml`.

It complements [PROOF_MANIFEST.md](PROOF_MANIFEST.md) (consumer-side proof manifests and signed reviewer decisions) by defining a submission and verification pipeline for external contributors running kernels on real NVIDIA GPUs.

## 1. What IS Proven

When `tools/hw_evidence_verify.py` returns `AGREES` or `DISAGREES` for a bundle in `mode = "gpu"` under the default CI flags (online GitHub verification enabled, compiled C++ `emu_runner`, base-branch verifier), the following properties are verified:

1. **Contributor SSH signing key attribution & bundle integrity.** `receipt.json` commits to the SHA-256 of `manifest.json`, `challenge.json`, and `batches.json`, and is signed with OpenSSH (`ssh-keygen -Y sign -n cuda-emulator-hw-evidence/2`). CI verifies the signature against **SSH Signing Keys only** from `https://api.github.com/users/<login>/ssh_signing_keys` (authentication-only keys on `github.com/<login>.keys` are rejected), and resolves the contributor's immutable numeric GitHub user ID.
2. **Maintainer-issued, recipient-bound, single-use challenge.** `challenge.json` must have `source = "github-issue-comment"` and `issued_by` in the base branch's `TRUSTED_MAINTAINERS`. CI fetches the exact GitHub issue comment by `receipt.challenge_comment_id`, verifies the comment author is in `TRUSTED_MAINTAINERS`, verifies the comment body contains an **exact structured JSON block** matching `challenge.json`, checks `comment.created_at` against `challenge.issued_at`, enforces `expires_at - issued_at <= 14 days`, verifies `challenge.recipient == receipt.contributor`, derives `seed_hex` via canonical JSON (no delimiter collisions), and rejects reuse of `challenge_id`, `challenge_comment_id`, or `batches_sha256` across bundles.
3. **Real C++ emulator recomputation & unbiased disagreement reporting.** CI builds `cuda_emulator` and `tools/hw_evidence/emu_runner.cpp` from the trusted base branch and recomputes every batch's expected output SHA-256 on CPU. A valid bundle that matches returns `AGREES`; a valid bundle whose outputs differ from the emulator returns `DISAGREES` (surfacing the exact mismatched batches in the CI Job Summary instead of silently discarding them).
4. **Binary & metadata consistency.** Every artifact path in `manifest.json` must be distinct, no unsigned extra files or symlinks may exist inside the bundle, `manifest.source.sha256` must match the base branch's tracked kernel `.cu` file, `kernel.cubin` must parse as a 64-bit little-endian `EM_CUDA` ELF exporting the exact mangled `STT_FUNC` kernel symbol (e.g. `_Z9block_sumPKjPj`), `kernel.ptx` and `cuobjdump_sass.txt` must declare that exact symbol and `target_arch`, and `nvidia-smi -q` (single GPU block) + `device_props.json` must agree on GPU UUID, name, driver, VBIOS, SM compute capability, and architecture family. If `evidence/hardware/canonical_cubins.json` pins a canonical cubin hash for `kernel_id@target_arch@cuda_toolkit_version`, the bundle's cubin must match it exactly.
5. **Untrusted PR isolation.** On pull requests (once merged to `main`), CI checks out the `base` branch for the verifier, `TRUSTED_MAINTAINERS`, kernel source, and compiled emulator, and reads only `evidence/hardware/**` from the PR head. A PR cannot alter its own verifier or inject raw Markdown into the CI summary (all untrusted strings are escaped).

## 2. What Is NOT Proven (Honest Limits)

**Without hardware remote attestation, nothing in this protocol cryptographically proves that a computation executed on a real NVIDIA GPU.**

Specifically:

- **CPU-emulated forgery:** A contributor with a valid GitHub account, a maintainer-issued challenge, and an SSH signing key can still run the CPU emulator on the challenge seed, compile the kernel offline with `nvcc`/`ptxas` (no physical GPU required), fabricate plausible `nvidia-smi -q` and `device_props.json` files, and sign `receipt.json`. CPU-only CI cannot cryptographically distinguish that bundle from a genuine unattested GPU run.
- **Source-to-cubin equivalence without a CUDA toolkit in CI:** Free GitHub-hosted CPU runners do not install the CUDA toolkit. Without a pinned hash in `evidence/hardware/canonical_cubins.json` or a maintainer rebuild with the same toolkit version, CI verifies ELF `EM_CUDA` structure, exact `STT_FUNC` symbol export, PTX directives, and SASS headers, but does **not** recompile `source -> PTX -> cubin` in CI.
- **Architecture coverage of `block_sum`:** The initial registered kernel (`block_sum`) performs deterministic `uint32` addition, which produces identical bytes on every correct architecture. It validates the end-to-end harness, cubin loading, signing, and CI pipeline; architecture-specific kernels (e.g., FP16/BF16/FP8/WMMA/math intrinsics) must be registered before claiming per-architecture behavioral parity.
- **Operational stability of live re-verification:** Re-verifying merged bundles against live GitHub APIs means a contributor rotating/deleting their SSH signing key, deleting a challenge comment, or editing the kernel source will cause historical bundles to fail live re-verification until archived or re-bound.

## 3. Trust Levels

Per `<kernel_id>@<target_arch>`, computed over valid `AGREES` bundles (and downgraded if any valid `DISAGREES` bundle exists):

- **`self-test`** — CPU self-test bundle only (`mode = "self-test"`, `is_real_gpu = false`). Zero hardware trust.
- **`single-attested`** — 1 valid signed GPU bundle agreeing with the emulator.
- **`cross-validated`** — Maximum independent set size `>= 2` among `AGREES` GPU bundles, where two bundles are independent only if they have **distinct GitHub numeric user IDs**, **distinct SSH signing key fingerprints**, AND **distinct normalized GPU UUIDs**.
- **`maintainer-reproduced`** — Includes an `AGREES` GPU bundle signed by a login in `TRUSTED_MAINTAINERS` (`0x666c6f`). Maintainers should sign receipts off the GPU host (never over forwarded `ssh-agent`).
- **`disagreement-reported`** — One or more valid GPU bundles returned `DISAGREES` against the compiled CPU emulator.

## 4. Optional Future Path: NVIDIA Confidential Computing GPU Attestation (`sm_90` / `sm_100` only)

NVIDIA provides cryptographic GPU attestation via the **NVIDIA Attestation Suite** (local and remote via NRAS, RIM, and OCSP):

- NVIDIA Attestation overview: <https://docs.nvidia.com/attestation/index.html>
- NVIDIA Attestation SDK (GPU & Switch Attestation prerequisites): <https://docs.nvidia.com/attestation/attestation-client-tools-sdk/latest/gpu_and_switch_attestation.html>
- NVIDIA Confidential Computing documentation: <https://docs.nvidia.com/nvtrust/index.html>

Per NVIDIA's documentation, GPU attestation requires a Confidential Virtual Machine (CVM) with a CC-capable **NVIDIA Hopper H100 (or later, e.g., H200 / Blackwell datacenter)** GPU SKU and CC/PPCIE driver. **Ampere GPUs (GA100 / CMP 170HX, `sm_80`), consumer GeForce/RTX GPUs, and GB10 (`sm_121`) do not support NVIDIA CC GPU attestation.**

Currently, `cc_attestation.json` is accepted only as an optional JSON artifact recorded as `cc_attestation_unverified_file_present: true` (it does **not** upgrade trust levels). Binding kernel outputs cryptographically in a future CC extension would require verifying both a CPU TEE report and GPU NRAS attestation token over a joint hash of `(nonce, cubin_sha256, batches_sha256)` against pinned NVIDIA RIM/JWKS roots. (The harness already generates 32-byte / 64-hex-char nonces matching `NVML_CC_GPU_CEC_NONCE_SIZE`.)
