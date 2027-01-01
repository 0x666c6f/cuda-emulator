## Hardware Validation Evidence Submission

- **Kernel ID:** ``
- **Target Architecture:** `sm_XX`
- **Challenge Issue / Comment URL:** 
- **Physical GPU Model:** 
- **CUDA Toolkit / Driver Version:** 
- **Optional Artifacts Included:** (none / `ncu_report.txt` / `cc_attestation.json`)

### Checklist

- [ ] Bundle was generated with `tools/hw_evidence_harness.py run --mode gpu` from a clean checkout of `main`.
- [ ] Bundle path is `evidence/hardware/<kernel_id>/<target_arch>/<github-handle>-<id>/`.
- [ ] `receipt.json.sig` was signed with an SSH key registered on my GitHub account (`namespace = cuda-emulator-hw-evidence/1`).
- [ ] Local verification passed: `python3 tools/hw_evidence_verify.py <bundle-dir>`.
- [ ] No secrets, private keys, or unrelated files are included.
