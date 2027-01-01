# Contributing Hardware Validation Evidence

External contributors with real NVIDIA GPUs can submit cryptographically signed, challenge-bound validation bundles for registered kernels. CI builds and runs the real C++ `cuda-emulator` on free CPU runners to verify every bundle and report whether hardware `AGREES` or `DISAGREES`.

Before submitting, read the [Hardware Evidence Threat Model](HARDWARE_EVIDENCE_THREAT_MODEL.md).

## Silicon Architecture Rule

Validate `sm_XX` only on physical silicon of that architecture:
- `sm_80`: Ampere datacenter GPUs (A100, GA100 / CMP 170HX)
- `sm_90` / `sm_90a`: Hopper GPUs (H100, H200)
- `sm_100` / `sm_100a`: Blackwell datacenter GPUs (B100, B200, GB200)
- `sm_121` / `sm_121a`: NVIDIA GB10 (e.g., DGX Spark)

## Prerequisites

- Linux with NVIDIA GPU driver, `nvidia-smi`, `nvcc`, `ptxas`, and `cuobjdump` in `PATH`
- Python 3.10+
- OpenSSH (`ssh-keygen`) with an **Ed25519 or ECDSA SSH Signing Key** registered under GitHub Settings -> SSH and GPG keys -> **Signing Keys** (authentication-only keys are rejected). Sign receipts locally off shared/rented GPU hosts (avoid forwarded `ssh-agent`).

## Step-by-Step Contributor Flow

### 1. Request a fresh challenge

Open an issue using the **Hardware Validation Challenge Request** template specifying `kernel_id`, `target_arch`, and your GPU model.

The maintainer will reply with a fenced `json` block containing your recipient-bound `challenge.json`.
1. Save that JSON block **verbatim** to `/tmp/challenge.json` (do not edit any field).
2. Note the numeric **comment ID** from the maintainer comment's URL (`#issuecomment-<COMMENT_ID>`).

### 2. Run the maintainer-owned harness on your GPU

From a clean checkout of `main`:

```sh
python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/challenge.json \
  --comment-id <COMMENT_ID> \
  --out-dir evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --contributor <your-github-handle> \
  --mode gpu \
  --device 0
```

This compiles the kernel source to `kernel.ptx` (`nvcc -ptx`), assembles **that exact PTX** to `kernel.cubin` (`ptxas`), disassembles with `cuobjdump -sass`, loads `kernel.cubin` via `cuModuleLoadDataEx` with its exact mangled symbol (`_Z9block_sumPKjPj`), queries `nvidia-smi -q -i <gpu-uuid>`, and emits `manifest.json`, `batches.json`, and `receipt.json`.

### 3. Sign the receipt with your GitHub SSH Signing Key

```sh
python3 tools/hw_evidence_harness.py sign \
  evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --key ~/.ssh/id_ed25519
```

### 4. Verify locally before opening a PR

```sh
python3 tools/hw_evidence_verify.py \
  evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --require-real-gpu
```

This runs with online GitHub signing-key and challenge-comment verification enabled by default.
Verdicts:
- `AGREES`: valid bundle, all batch outputs match the CPU emulator bit-for-bit.
- `DISAGREES`: valid bundle, but one or more batches differ from the CPU emulator (please still open the PR — genuine hardware disagreements are high-value bug reports!).
- `INVALID`: malformed, tampered, or failed signature/challenge check.

### 5. Open a Pull Request

Commit only your bundle directory under `evidence/hardware/<kernel_id>/<target_arch>/<your-github-handle>-<id>/` on a new branch from `main` and open a PR using the **Hardware Evidence Submission** template.

## Self-Test Mode (No GPU Required)

```sh
python3 tools/hw_evidence_harness.py challenge \
  --challenge-id selftest-local-01 \
  --kernel block_sum \
  --arch sm_80 \
  --recipient selftest-user \
  --source self-test \
  --out /tmp/selftest-challenge.json

python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/selftest-challenge.json \
  --out-dir /tmp/selftest-bundle \
  --contributor selftest-user \
  --mode self-test

ssh-keygen -t ed25519 -N "" -f /tmp/selftest_key -q
python3 tools/hw_evidence_harness.py sign /tmp/selftest-bundle --key /tmp/selftest_key
echo "selftest-user namespaces=\"cuda-emulator-hw-evidence/2\" $(cat /tmp/selftest_key.pub)" > /tmp/selftest_signers
python3 tools/hw_evidence_verify.py /tmp/selftest-bundle \
  --allowed-signers /tmp/selftest_signers \
  --allow-self-test \
  --offline-no-github
```
