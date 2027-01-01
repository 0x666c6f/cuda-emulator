## Hardware Validation Evidence Submission

- **Kernel ID:** ``
- **Target Architecture:** `sm_XX`
- **Challenge Issue & Comment ID:** `#issuecomment-`
- **Physical GPU Model:** 
- **CUDA Toolkit / Driver Version:** 
- **Expected Verdict:** (`AGREES` / `DISAGREES`)

### Checklist

- [ ] Bundle was generated with `tools/hw_evidence_harness.py run --mode gpu --comment-id <ID>` from a clean checkout of `main`.
- [ ] Bundle path is `evidence/hardware/<kernel_id>/<target_arch>/<github-handle>-<id>/` and PR touches only evidence files.
- [ ] `receipt.json.sig` was signed with an **SSH Signing Key** registered on my GitHub account (`namespace = cuda-emulator-hw-evidence/2`).
- [ ] Local verification succeeded: `python3 tools/hw_evidence_verify.py <bundle-dir> --require-real-gpu`.
- [ ] No secrets, private keys, or unrelated files are included.
