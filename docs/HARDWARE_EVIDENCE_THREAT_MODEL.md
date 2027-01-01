# Hardware Validation Evidence — Threat Model

This document states **what the hardware evidence protocol proves**, **what it does not prove**, and how it raises the cost of forgery for external GPU validation submissions to `cuda-emulator`.

It complements [PROOF_MANIFEST.md](PROOF_MANIFEST.md) (which verifies consumer-side proof manifests and signed reviewer decisions) by defining a zero-trust submission and verification pipeline for external contributors running kernels on real NVIDIA GPUs.

## 1. What IS Proven

When `tools/hw_evidence_verify.py` returns `PASS` for a bundle in `mode = "gpu"`, the following properties are cryptographically or deterministically verified without trusting the contributor:

1. **Exact kernel identity.** `manifest.json` binds the SHA-256 of the repository's tracked kernel source (`.cu`), the generated PTX (`.ptx`), the compiled CUBIN (`.cubin`) loaded via `cuModuleLoadDataEx`, the `cuobjdump -sass` disassembly, the emulator commit SHA, the CUDA toolkit version, target `sm_XX` architecture, and build flags. Any mismatch with the repository's current kernel source or any bundle artifact causes immediate rejection.
2. **Freshness and anti-replay (challenge-response).** The 64-bit PRNG seed (`seed_hex`) is deterministically derived from a fresh, unpredictable challenge (`SHA-256("cuda-emulator-hw-challenge/1:" || challenge_id || ":" || kernel_id || ":" || target_arch || ":" || nonce)[:16]`), issued via a maintainer GitHub issue comment (or recent `main` commit). `submitted_at` must fall within `[issued_at, expires_at]`. Results cannot be precomputed for an unknown seed or replayed across challenges.
3. **Bit-for-bit functional agreement with the CPU emulator.** The verifier independently regenerates every batch's inputs on CPU using the same SplitMix64 stream, runs the maintainer-owned emulator/reference evaluator, and checks every per-batch output SHA-256 bit-for-bit.
4. **Contributor attribution and bundle integrity.** `receipt.json` commits to the SHA-256 of `manifest.json`, `challenge.json`, and `batches.json`, and is signed with OpenSSH (`ssh-keygen -Y sign -n cuda-emulator-hw-evidence/1`). CI verifies the signature against the contributor's public SSH keys published on GitHub (`users/<login>/ssh_signing_keys` and `https://github.com/<login>.keys`).
5. **Internal hardware metadata consistency.** `nvidia-smi -q` (product name, GPU UUID, VBIOS version, driver version), `device_props.json` (`cudaGetDeviceProperties`, compute capability `sm_{major}{minor}`), `cuobjdump -sass` (target `sm_XX` header and kernel symbol), and `manifest.json` must all agree. A contributor cannot claim `sm_90a` or `sm_100` results using a `device_props.json` from `sm_80` or `sm_121` silicon.
6. **Separation of self-test bundles.** `mode = "self-test"` bundles carry an explicit `SELF-TEST-NOT-REAL-HARDWARE` sentinel in every synthetic hardware artifact, are rejected in `gpu` mode, and never contribute to hardware trust levels.

## 2. What Is NOT Proven (Honest Limits)

**Without hardware remote attestation, nothing in this protocol cryptographically proves that a computation executed on a real NVIDIA GPU.**

Specifically, a determined adversary with a valid GitHub account and SSH key *could*:

- Run the CPU emulator (or a custom CPU program) on the freshly issued challenge seed to obtain the exact expected output fingerprints.
- Compile the kernel with `nvcc -cubin -arch=sm_XX` (which does not require a physical GPU of that architecture) and run `cuobjdump -sass` offline.
- Fabricate plausible `nvidia-smi -q`, `device_props.json`, timing, and even Nsight Compute text files.
- Sign `receipt.json` with their real GitHub SSH key and open a PR.

CI cannot cryptographically distinguish that forged bundle from a genuine run on unattested silicon. Anyone claiming "100% cryptographic proof of GPU execution" on standard consumer, workstation, or non-CC datacenter GPUs is overstating what is possible.

## 3. How the Protocol Makes Forgery Costly and Detectable

Rather than pretending remote attestation exists where it does not, the protocol uses layered controls:

| Control | What it defeats |
|---|---|
| **Fresh challenge seed** | Precomputation, cached results, and replay from another kernel or commit. |
| **Source + PTX + CUBIN + SASS hash binding** | Bait-and-switch between kernels, silent flag changes, or uncompiled source claims. |
| **Hardware-only artifacts** (`nvidia-smi -q`, `cudaGetDeviceProperties`, timings, optional Nsight Compute `ncu` hardware counters) | Lazy spoofing; inconsistencies in PCI topology, SM count, VBIOS, driver, or SASS catch unsophisticated fakes. |
| **Cross-validation (`cross-validated`)** | Single-actor forgery: requires `>= 2` independent verified GPU bundles with **distinct GitHub contributors**, **distinct SSH key fingerprints**, and **distinct GPU UUIDs**. |
| **Maintainer reproduction (`maintainer-reproduced`)** | External collusion on architectures the maintainer owns (e.g., GB10 `sm_121a`) or spot-checks on rented datacenter GPUs. |
| **Hardware canaries** | Where real silicon has documented arch-specific behavior (e.g., rounding edge cases, NaN payload propagation, or arch-specific instruction semantics where the emulator or another arch diverges), a CPU-only forger must already know the exact silicon behavior to match genuine hardware runs. |

## 4. Trust Levels

The verifier aggregates all passing bundles per `<kernel_id>@<target_arch>`:

- **`self-test`** — CPU emulator self-test bundle only. Proves pipeline plumbing only; **zero** hardware trust.
- **`single-attested`** — 1 valid signed GPU bundle verified against the emulator.
- **`cross-validated`** — `>= 2` valid signed GPU bundles with distinct contributors, distinct SSH key fingerprints, and distinct GPU UUIDs.
- **`maintainer-reproduced`** — Includes a valid signed GPU bundle signed by the maintainer (`0x666c6f`).
- **`maintainer-reproduced+cross-validated`** — Maintainer reproduction plus independent cross-validation.

## 5. Optional Path: NVIDIA Confidential Computing GPU Attestation (`sm_90` / `sm_100` only)

NVIDIA provides cryptographic GPU attestation through the **NVIDIA Attestation Suite** (local attestation and remote attestation via NVIDIA Remote Attestation Service — NRAS — backed by Reference Integrity Manifests — RIM — and OCSP):

- NVIDIA Attestation overview: <https://docs.nvidia.com/attestation/index.html>
- NVIDIA Attestation SDK (GPU & Switch Attestation prerequisites): <https://docs.nvidia.com/attestation/attestation-client-tools-sdk/latest/gpu_and_switch_attestation.html>
- NVIDIA Confidential Computing documentation: <https://docs.nvidia.com/nvtrust/index.html>

Per NVIDIA's documentation, GPU attestation requires:
1. A Confidential Virtual Machine (CVM) with an **NVIDIA Hopper H100 (or later) GPU SKU that supports Confidential Computing** (such as H100, H200, or Blackwell datacenter GPUs in CC mode).
2. An NVIDIA GPU driver with Confidential Computing / PPCIE support.

**Hardware scope limitation:**
- **Supported (optional):** Datacenter Hopper (`sm_90`) and Blackwell (`sm_100`) GPUs running in Confidential Computing mode.
- **Not supported:** Ampere GPUs (e.g., GA100 / CMP 170HX, `sm_80`), consumer GeForce/RTX GPUs, and desktop/workstation GB10 (`sm_121`) systems do not support NVIDIA CC GPU attestation.

Contributors running on CC-enabled Hopper/Blackwell VMs may attach an optional `cc_attestation.json` artifact (passed via `--cc-attestation`) containing an NRAS EAT/JWT attestation token bound to the challenge `nonce`. The manifest records its SHA-256 and the verifier reports `cc_attestation_present`. Note that full cryptographic verification of NRAS tokens against NVIDIA's RIM/JWKS trust roots is an optional future extension and is not yet enforced by default in free CI.
