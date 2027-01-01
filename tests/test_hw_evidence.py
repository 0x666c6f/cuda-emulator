"""Unit and adversarial tests for the hardware validation evidence protocol."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import hw_evidence_harness as harness
from tools import hw_evidence_verify as verifier
from tools.hw_evidence import MAINTAINER_LOGIN, SIGNING_NAMESPACE
from tools.hw_evidence.common import (
    EvidenceError,
    canonical_json_bytes,
    compute_expected_batches,
    derive_challenge_seed,
    generate_u32_inputs,
    run_block_sum_reference,
    sha256_file,
)


def make_ssh_key(dirpath: Path, name: str) -> tuple[Path, str]:
    key_path = dirpath / name
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-q"],
        check=True,
    )
    pub = (dirpath / f"{name}.pub").read_text(encoding="utf-8").strip()
    return key_path, pub


def write_allowed_signers(path: Path, entries: list[tuple[str, str]]) -> None:
    lines = [f'{principal} namespaces="{SIGNING_NAMESPACE}" {pubkey}' for principal, pubkey in entries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def resign_bundle(bundle_dir: Path, key_path: Path) -> None:
    """Recompute manifest/receipt hashes and re-sign after mutating bundle files in a test."""
    manifest_path = bundle_dir / "manifest.json"
    challenge_path = bundle_dir / "challenge.json"
    batches_path = bundle_dir / "batches.json"
    receipt_path = bundle_dir / "receipt.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, entry in manifest["artifacts"].items():
        entry["sha256"] = sha256_file(bundle_dir / entry["path"])
    manifest_path.write_bytes(canonical_json_bytes(manifest))

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["manifest_sha256"] = sha256_file(manifest_path)
    receipt["challenge_sha256"] = sha256_file(challenge_path)
    receipt["batches_sha256"] = sha256_file(batches_path)
    receipt_path.write_bytes(canonical_json_bytes(receipt))

    sig_path = bundle_dir / "receipt.json.sig"
    if sig_path.exists():
        sig_path.unlink()
    subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key_path), "-n", SIGNING_NAMESPACE, str(receipt_path)],
        check=True,
        capture_output=True,
    )


def make_synthetic_gpu_bundle(
    work_dir: Path,
    *,
    name: str,
    contributor: str,
    key_path: Path,
    target_arch: str = "sm_80",
    major: int = 8,
    minor: int = 0,
    gpu_uuid: str = "GPU-11111111-2222-3333-4444-555555555555",
    product_name: str = "NVIDIA CMP 170HX",
    nonce: str = "0123456789abcdef0123456789abcdef",
) -> Path:
    """Build a schema-valid synthetic GPU bundle for unit testing verifier logic."""
    bundle_dir = work_dir / name
    challenge_path = work_dir / f"{name}_challenge.json"
    harness.main([
        "challenge",
        "--challenge-id", f"gh-issue-1-comment-{name}",
        "--kernel", "block_sum",
        "--arch", target_arch,
        "--source", "github-issue-comment",
        "--nonce", nonce,
        "--issue-number", "1",
        "--comment-id", "42",
        "--out", str(challenge_path),
    ])
    # Start from self-test generator, then replace hardware artifacts with valid GPU-mode fixtures.
    harness.main([
        "run",
        "--challenge", str(challenge_path),
        "--out-dir", str(bundle_dir),
        "--contributor", contributor,
        "--mode", "self-test",
        "--batches", "4",
        "--repo-root", str(ROOT),
    ])
    (bundle_dir / "kernel.ptx").write_text(
        f".version 8.5\n.target {target_arch}\n.address_size 64\n.visible .entry block_sum() {{ ret; }}\n",
        encoding="utf-8",
    )
    (bundle_dir / "kernel.cubin").write_bytes(b"\x7fELF-mock-cubin-" + target_arch.encode("ascii"))
    (bundle_dir / "cuobjdump_sass.txt").write_text(
        f"Fatbin elf code:\n================\narch = sm_{major}{minor}\n"
        f"\tcode for sm_{major}{minor}\n\t\tFunction : block_sum\n        /*0000*/ EXIT ;\n",
        encoding="utf-8",
    )
    (bundle_dir / "nvidia_smi_q.txt").write_text(
        "Driver Version                            : 580.196.07\n"
        "Attached GPUs                             : 1\n"
        "GPU 00000000:01:00.0\n"
        f"    Product Name                          : {product_name}\n"
        f"    GPU UUID                              : {gpu_uuid}\n"
        "    VBIOS Version                         : 92.00.68.00.01\n",
        encoding="utf-8",
    )
    (bundle_dir / "device_props.json").write_bytes(
        canonical_json_bytes({
            "device_index": 0,
            "name": product_name,
            "uuid": gpu_uuid,
            "major": major,
            "minor": minor,
            "multi_processor_count": 70,
            "total_global_mem": 8589934592,
            "shared_mem_per_block": 49152,
            "warp_size": 32,
            "pci_bus_id": 1,
            "pci_device_id": 0,
            "cuda_driver_version": 13050,
            "cuda_runtime_version": 13050,
        })
    )

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["mode"] = "gpu"
    manifest["is_real_gpu"] = True
    manifest["cuda_toolkit_version"] = "13.5.1"
    manifest["build_flags"] = [f"-arch={target_arch}", "-O2"]
    manifest["hardware"] = {
        "product_name": product_name,
        "gpu_uuid": gpu_uuid,
        "vbios_version": "92.00.68.00.01",
        "driver_version": "580.196.07",
    }
    (bundle_dir / "manifest.json").write_bytes(canonical_json_bytes(manifest))

    receipt = json.loads((bundle_dir / "receipt.json").read_text(encoding="utf-8"))
    receipt["mode"] = "gpu"
    receipt["is_real_gpu"] = True
    (bundle_dir / "receipt.json").write_bytes(canonical_json_bytes(receipt))

    resign_bundle(bundle_dir, key_path)
    return bundle_dir


class TestHardwareEvidenceProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test-hw-ev-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_determinism_and_seed_derivation(self) -> None:
        s1 = derive_challenge_seed("c1", "block_sum", "sm_80", "deadbeef")
        s2 = derive_challenge_seed("c1", "block_sum", "sm_80", "deadbeef")
        s3 = derive_challenge_seed("c1", "block_sum", "sm_90a", "deadbeef")
        self.assertEqual(len(s1), 16)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

        ins = generate_u32_inputs(int(s1, 16), 0, 512)
        self.assertEqual(len(ins), 512)
        b1 = run_block_sum_reference(ins)
        b2 = run_block_sum_reference(ins)
        self.assertEqual(b1, b2)
        self.assertEqual(len(b1), 32)

    def test_committed_self_test_example_bundle(self) -> None:
        example_dir = ROOT / "evidence" / "hardware" / "examples" / "block_sum-self-test"
        signers = ROOT / "evidence" / "hardware" / "examples" / "self-test-allowed-signers"
        if not example_dir.exists():
            self.skipTest("example bundle not generated yet")
        verdict = verifier.verify_bundle(
            example_dir,
            repo_root=ROOT,
            allowed_signers=signers,
            allow_self_test=True,
        )
        self.assertEqual(verdict["status"], "PASS")
        self.assertEqual(verdict["mode"], "self-test")
        self.assertFalse(verdict["is_real_gpu"])
        trust = verifier.compute_trust_levels([verdict])
        self.assertEqual(trust["block_sum@sm_80"]["trust_level"], "self-test")

        # Must be rejected when requiring real GPU.
        with self.assertRaises(EvidenceError):
            verifier.verify_bundle(
                example_dir,
                repo_root=ROOT,
                allowed_signers=signers,
                allow_self_test=True,
                require_real_gpu=True,
            )

    def test_self_test_end_to_end_and_rejections(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k1")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])

        ch = self.tmp / "challenge.json"
        harness.main([
            "challenge",
            "--challenge-id", "selftest-01",
            "--kernel", "block_sum",
            "--arch", "sm_121a",
            "--source", "self-test",
            "--nonce", "aabbccddeeff0011",
            "--out", str(ch),
        ])
        bdir = self.tmp / "bundle"
        harness.main([
            "run",
            "--challenge", str(ch),
            "--out-dir", str(bdir),
            "--contributor", "alice",
            "--mode", "self-test",
            "--batches", "4",
            "--repo-root", str(ROOT),
        ])
        harness.main(["sign", str(bdir), "--key", str(key)])

        # Rejected without --allow-self-test
        with self.assertRaises(EvidenceError):
            verifier.verify_bundle(bdir, repo_root=ROOT, allowed_signers=signers, allow_self_test=False)

        # Passes with --allow-self-test
        v = verifier.verify_bundle(bdir, repo_root=ROOT, allowed_signers=signers, allow_self_test=True)
        self.assertEqual(v["status"], "PASS")
        self.assertEqual(v["batches_verified"], 4)

    def test_adversarial_mutations_all_rejected(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k_adv")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])

        base = make_synthetic_gpu_bundle(self.tmp, name="valid_gpu", contributor="alice", key_path=key)
        v = verifier.verify_bundle(base, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)
        self.assertEqual(v["status"], "PASS")

        # 1. Tampered signature (modify receipt after signing)
        b1 = self.tmp / "bad_sig"
        shutil.copytree(base, b1)
        rcpt = json.loads((b1 / "receipt.json").read_text(encoding="utf-8"))
        rcpt["contributor"] = "alice"
        (b1 / "receipt.json").write_text(json.dumps(rcpt, indent=4), encoding="utf-8")
        with self.assertRaisesRegex(EvidenceError, "SSH signature verification failed"):
            verifier.verify_bundle(b1, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 2. Tampered batch output fingerprint (re-signed by attacker)
        b2 = self.tmp / "bad_batch"
        shutil.copytree(base, b2)
        batches = json.loads((b2 / "batches.json").read_text(encoding="utf-8"))
        batches["batches"][0]["output_sha256"] = "0" * 64
        (b2 / "batches.json").write_bytes(canonical_json_bytes(batches))
        resign_bundle(b2, key)
        with self.assertRaisesRegex(EvidenceError, "batch 0 output SHA-256 mismatch"):
            verifier.verify_bundle(b2, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 3. Tampered kernel source SHA-256
        b3 = self.tmp / "bad_src"
        shutil.copytree(base, b3)
        man = json.loads((b3 / "manifest.json").read_text(encoding="utf-8"))
        man["source"]["sha256"] = "f" * 64
        (b3 / "manifest.json").write_bytes(canonical_json_bytes(man))
        resign_bundle(b3, key)
        with self.assertRaisesRegex(EvidenceError, "kernel source SHA-256 mismatch"):
            verifier.verify_bundle(b3, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 4. Arch spoofing: manifest claims sm_90a while device_props has sm_80
        b4 = self.tmp / "bad_arch"
        shutil.copytree(base, b4)
        dp = json.loads((b4 / "device_props.json").read_text(encoding="utf-8"))
        dp["major"] = 9
        dp["minor"] = 0
        (b4 / "device_props.json").write_bytes(canonical_json_bytes(dp))
        resign_bundle(b4, key)
        with self.assertRaisesRegex(EvidenceError, "compute capability"):
            verifier.verify_bundle(b4, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 5. UUID mismatch between nvidia-smi and manifest
        b5 = self.tmp / "bad_uuid"
        shutil.copytree(base, b5)
        smi = (b5 / "nvidia_smi_q.txt").read_text(encoding="utf-8").replace(
            "GPU-11111111-2222-3333-4444-555555555555",
            "GPU-99999999-2222-3333-4444-555555555555",
        )
        (b5 / "nvidia_smi_q.txt").write_text(smi, encoding="utf-8")
        resign_bundle(b5, key)
        with self.assertRaisesRegex(EvidenceError, "nvidia_smi_q.txt gpu_uuid"):
            verifier.verify_bundle(b5, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 6. Challenge seed mismatch
        b6 = self.tmp / "bad_seed"
        shutil.copytree(base, b6)
        ch = json.loads((b6 / "challenge.json").read_text(encoding="utf-8"))
        ch["nonce"] = "ffffffffffffffffffffffffffffffff"
        (b6 / "challenge.json").write_bytes(canonical_json_bytes(ch))
        resign_bundle(b6, key)
        with self.assertRaisesRegex(EvidenceError, "challenge.seed_hex mismatch"):
            verifier.verify_bundle(b6, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 7. Expired challenge
        b7 = self.tmp / "expired"
        shutil.copytree(base, b7)
        ch = json.loads((b7 / "challenge.json").read_text(encoding="utf-8"))
        ch["issued_at"] = "2020-01-01T00:00:00Z"
        ch["expires_at"] = "2020-01-02T00:00:00Z"
        (b7 / "challenge.json").write_bytes(canonical_json_bytes(ch))
        resign_bundle(b7, key)
        with self.assertRaisesRegex(EvidenceError, "challenge expired"):
            verifier.verify_bundle(b7, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        # 8. Extra unknown field in manifest (strict schema)
        b8 = self.tmp / "extra_field"
        shutil.copytree(base, b8)
        man = json.loads((b8 / "manifest.json").read_text(encoding="utf-8"))
        man["untrusted_extra"] = True
        (b8 / "manifest.json").write_bytes(canonical_json_bytes(man))
        resign_bundle(b8, key)
        with self.assertRaisesRegex(EvidenceError, "unexpected fields"):
            verifier.verify_bundle(b8, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

    def test_trust_levels_and_sybil_resistance(self) -> None:
        k_alice, pub_alice = make_ssh_key(self.tmp, "key_alice")
        k_bob, pub_bob = make_ssh_key(self.tmp, "key_bob")
        k_maint, pub_maint = make_ssh_key(self.tmp, "key_maint")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(
            signers,
            [("alice", pub_alice), ("bob", pub_bob), (MAINTAINER_LOGIN, pub_maint)],
        )

        b_alice = make_synthetic_gpu_bundle(
            self.tmp, name="alice1", contributor="alice", key_path=k_alice,
            gpu_uuid="GPU-aaaaaaaa-1111-1111-1111-111111111111", nonce="1111",
        )
        # Same GPU UUID submitted by bob -> must NOT upgrade to cross-validated!
        b_bob_same_uuid = make_synthetic_gpu_bundle(
            self.tmp, name="bob_same", contributor="bob", key_path=k_bob,
            gpu_uuid="GPU-aaaaaaaa-1111-1111-1111-111111111111", nonce="2222",
        )
        # Distinct GPU UUID submitted by bob -> upgrades to cross-validated!
        b_bob_diff_uuid = make_synthetic_gpu_bundle(
            self.tmp, name="bob_diff", contributor="bob", key_path=k_bob,
            gpu_uuid="GPU-bbbbbbbb-2222-2222-2222-222222222222", nonce="3333",
        )
        b_maint = make_synthetic_gpu_bundle(
            self.tmp, name="maint", contributor=MAINTAINER_LOGIN, key_path=k_maint,
            gpu_uuid="GPU-cccccccc-3333-3333-3333-333333333333", nonce="4444",
        )

        va = verifier.verify_bundle(b_alice, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)
        vb_same = verifier.verify_bundle(b_bob_same_uuid, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)
        vb_diff = verifier.verify_bundle(b_bob_diff_uuid, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)
        vm = verifier.verify_bundle(b_maint, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True)

        self.assertEqual(verifier.compute_trust_levels([va])["block_sum@sm_80"]["trust_level"], "single-attested")
        self.assertEqual(verifier.compute_trust_levels([va, vb_same])["block_sum@sm_80"]["trust_level"], "single-attested")
        self.assertEqual(verifier.compute_trust_levels([va, vb_diff])["block_sum@sm_80"]["trust_level"], "cross-validated")
        self.assertEqual(verifier.compute_trust_levels([vm])["block_sum@sm_80"]["trust_level"], "maintainer-reproduced")
        self.assertEqual(
            verifier.compute_trust_levels([va, vm])["block_sum@sm_80"]["trust_level"],
            "maintainer-reproduced+cross-validated",
        )


if __name__ == "__main__":
    unittest.main()
