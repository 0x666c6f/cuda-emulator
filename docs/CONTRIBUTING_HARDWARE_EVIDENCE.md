# Contributing Hardware Validation Evidence

External contributors with real NVIDIA GPUs can submit cryptographically signed, challenge-bound validation bundles for supported kernels. CI verifies every bundle on standard CPU-only runners (no GPU required) by checking signatures, artifact hashes, hardware consistency, and recomputing every batch fingerprint on the CPU emulator.

Before submitting, read the [Hardware Evidence Threat Model](HARDWARE_EVIDENCE_THREAT_MODEL.md) so the trust boundaries are clear.

## Important: Silicon Architecture Rule

You can only validate `sm_XX` on a physical GPU of that architecture:
- `sm_80`: Ampere datacenter GPUs (A100, GA100 / CMP 170HX)
- `sm_90` / `sm_90a`: Hopper GPUs (H100, H200)
- `sm_100` / `sm_100a`: Blackwell datacenter GPUs (B100, B200, GB200)
- `sm_121` / `sm_121a`: NVIDIA GB10 (e.g., DGX Spark)

The verifier checks that `device_props.json` (`cudaGetDeviceProperties`), `nvidia-smi -q`, `cuobjdump -sass`, and `manifest.json` all match the declared `target_arch`.

## Prerequisites

- Linux with NVIDIA GPU driver, `nvidia-smi`, `nvcc`, and `cuobjdump` in `PATH`
- Python 3.10+
- OpenSSH (`ssh-keygen`) with an SSH key registered on your GitHub account (as a Signing Key or Authentication Key, visible at `https://github.com/<your-handle>.keys` or `https://api.github.com/users/<your-handle>/ssh_signing_keys`)

## Step-by-Step Contributor Flow

### 1. Request a fresh challenge

Open an issue using the **Hardware Validation Challenge Request** template specifying the target `kernel_id` (e.g. `block_sum`), `target_arch` (e.g. `sm_80`), and your GPU model.

The maintainer will reply with a fresh `challenge.json` containing an unpredictable `nonce`, derived `seed_hex`, and expiration window (typically 7 days). Save that JSON to `/tmp/challenge.json`.

*(To test the pipeline locally without a GPU or challenge, see [Self-test mode](#self-test-mode-no-gpu-required) below.)*

### 2. Run the maintainer-owned harness on your GPU

From a clean checkout of `main`:

```sh
python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/challenge.json \
  --out-dir evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --contributor <your-github-handle> \
  --mode gpu \
  --device 0
```

What this does automatically:
1. Compiles the exact kernel source to `kernel.ptx` and `kernel.cubin` for `target_arch`.
2. Captures `cuobjdump -sass kernel.cubin` and `nvidia-smi -q -i <device>`.
3. Builds and runs `tools/hw_evidence/gpu_runner.cu`, which loads **that exact `kernel.cubin`** via `cuModuleLoadDataEx`, generates deterministic SplitMix64 inputs from `seed_hex`, executes all batches on your GPU, records `device_props.json` and per-batch SHA-256 fingerprints (`batches.json`).
4. Writes `manifest.json` (binding every SHA-256) and `receipt.json`.

Optional flags:
- `--with-ncu`: also capture an Nsight Compute (`ncu`) hardware counter report (`ncu_report.txt`).
- `--cc-attestation /path/to/cc_attestation.json`: attach an NVIDIA Confidential Computing NRAS attestation token (Hopper/Blackwell CC VMs only).
- `--save-raw-outputs`: retain raw per-batch binary outputs alongside their SHA-256 fingerprints.

### 3. Sign the receipt with your GitHub SSH key

```sh
python3 tools/hw_evidence_harness.py sign \
  evidence/hardware/block_sum/sm_80/<your-github-handle>-01 \
  --key ~/.ssh/id_ed25519
```

This runs `ssh-keygen -Y sign -f ~/.ssh/id_ed25519 -n cuda-emulator-hw-evidence/1 receipt.json` and creates `receipt.json.sig`.

### 4. Verify locally before opening a PR

```sh
python3 tools/hw_evidence_verify.py \
  evidence/hardware/block_sum/sm_80/<your-github-handle>-01
```

This fetches your public key from GitHub, verifies the signature, checks every hash and hardware artifact, recomputes all batch fingerprints on CPU, and prints the Markdown verdict table.

### 5. Open a Pull Request

Commit your bundle directory under `evidence/hardware/<kernel_id>/<target_arch>/<your-github-handle>-<id>/` on a new branch from `main` and open a PR using the **Hardware Evidence Submission** template.

The `Hardware Evidence` GitHub Actions workflow will run automatically on free CPU runners and publish the verification verdict and updated trust level in the job summary.

## Self-Test Mode (No GPU Required)

To test the harness and verifier end-to-end on CPU without a GPU:

```sh
# 1. Generate a disposable self-test challenge
python3 tools/hw_evidence_harness.py challenge \
  --challenge-id selftest-local-01 \
  --kernel block_sum \
  --arch sm_80 \
  --source self-test \
  --out /tmp/selftest-challenge.json

# 2. Run in self-test mode (CPU emulator only; NEVER accepted as real GPU evidence)
python3 tools/hw_evidence_harness.py run \
  --challenge /tmp/selftest-challenge.json \
  --out-dir /tmp/selftest-bundle \
  --contributor selftest-user \
  --mode self-test

# 3. Sign with a disposable key and verify with --allow-self-test
ssh-keygen -t ed25519 -N "" -f /tmp/selftest_key -q
python3 tools/hw_evidence_harness.py sign /tmp/selftest-bundle --key /tmp/selftest_key
echo "selftest-user namespaces=\"cuda-emulator-hw-evidence/1\" $(cat /tmp/selftest_key.pub)" > /tmp/selftest_signers
python3 tools/hw_evidence_verify.py /tmp/selftest-bundle \
  --allowed-signers /tmp/selftest_signers \
  --allow-self-test
```
