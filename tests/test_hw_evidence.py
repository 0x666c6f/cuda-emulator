"""Unit and adversarial regression tests for the hardware validation evidence protocol."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import hw_evidence_harness as harness
from tools import hw_evidence_verify as verifier
from tools.hw_evidence import MAINTAINER_LOGIN, SIGNING_NAMESPACE
from tools.hw_evidence.common import (
    ELFCLASS64,
    ELFDATA2LSB,
    EM_CUDA,
    SHT_SYMTAB,
    STT_FUNC,
    EvidenceError,
    canonical_json_bytes,
    derive_challenge_seed,
    generate_u32_inputs,
    md_escape,
    parse_nvidia_smi_q,
    run_block_sum_reference,
    sha256_file,
)


def build_minimal_cuda_elf64(func_symbols: list[str]) -> bytes:
    """Build a valid 64-bit little-endian EM_CUDA ELF binary exporting func_symbols."""
    strtab = bytearray(b"\x00")
    symtab = bytearray(24)  # STN_UNDEF
    for name in func_symbols:
        name_off = len(strtab)
        strtab.extend(name.encode("ascii") + b"\x00")
        symtab.extend(struct.pack("<IBBHQQ", name_off, (1 << 4) | STT_FUNC, 0, 1, 0, 16))

    ehdr_size = 64
    sh_size = 64
    shnum = 3
    symtab_off = ehdr_size
    strtab_off = symtab_off + len(symtab)
    shoff = strtab_off + len(strtab)

    ehdr = bytearray(ehdr_size)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = ELFCLASS64
    ehdr[5] = ELFDATA2LSB
    ehdr[6] = 1
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16,
                     2, EM_CUDA, 1, 0, 0, shoff, 0, ehdr_size, 0, 0, sh_size, shnum, 0)

    sh_null = bytes(sh_size)
    sh_symtab = struct.pack("<IIQQQQIIQQ", 0, SHT_SYMTAB, 0, 0, symtab_off, len(symtab), 2, 1, 8, 24)
    sh_strtab = struct.pack("<IIQQQQIIQQ", 0, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0)

    return bytes(ehdr) + bytes(symtab) + bytes(strtab) + sh_null + sh_symtab + sh_strtab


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
    manifest_path = bundle_dir / "manifest.json"
    challenge_path = bundle_dir / "challenge.json"
    batches_path = bundle_dir / "batches.json"
    receipt_path = bundle_dir / "receipt.json"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, entry in manifest["artifacts"].items():
        entry["sha256"] = sha256_file(bundle_dir / entry["path"])
    if "optional_artifacts" in manifest:
        for key, entry in manifest["optional_artifacts"].items():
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


def make_valid_gpu_bundle(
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
    product_arch: str = "Ampere",
    nonce: str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    comment_id: int = 1001,
    batches: int = 16,
) -> Path:
    bundle_dir = work_dir / name
    challenge_path = work_dir / f"{name}_challenge.json"
    harness.main([
        "challenge",
        "--challenge-id", f"gh-issue-1-{name}",
        "--kernel", "block_sum",
        "--arch", target_arch,
        "--recipient", contributor,
        "--source", "github-issue-comment",
        "--nonce", nonce,
        "--issue-number", "1",
        "--out", str(challenge_path),
    ])
    harness.main([
        "run",
        "--challenge", str(challenge_path),
        "--out-dir", str(bundle_dir),
        "--contributor", contributor,
        "--mode", "self-test",
        "--batches", str(batches),
        "--repo-root", str(ROOT),
    ])
    sym = "_Z9block_sumPKjPj"
    (bundle_dir / "kernel.ptx").write_text(
        f".version 8.5\n.target {target_arch}\n.address_size 64\n"
        f".visible .entry {sym}(.param .u64 p0, .param .u64 p1) {{ ret; }}\n",
        encoding="utf-8",
    )
    (bundle_dir / "kernel.cubin").write_bytes(build_minimal_cuda_elf64([sym]))
    (bundle_dir / "cuobjdump_sass.txt").write_text(
        f"Fatbin elf code:\n================\narch = sm_{major}{minor}\n"
        f"\tcode for sm_{major}{minor}\n\t\tFunction : {sym}\n        /*0000*/ EXIT ;\n",
        encoding="utf-8",
    )
    (bundle_dir / "nvidia_smi_q.txt").write_text(
        "Driver Version                            : 580.196.07\n"
        "Attached GPUs                             : 1\n"
        "GPU 00000000:01:00.0\n"
        f"    Product Name                          : {product_name}\n"
        f"    Product Architecture                  : {product_arch}\n"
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
    receipt["challenge_comment_id"] = comment_id
    (bundle_dir / "receipt.json").write_bytes(canonical_json_bytes(receipt))

    resign_bundle(bundle_dir, key_path)
    return bundle_dir


class TestHardwareEvidenceProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test-hw-ev-"))
        emu_env = os.environ.get("HW_EMU_BIN")
        self.emu_bin = Path(emu_env) if emu_env and Path(emu_env).is_file() else None

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_h20_seed_canonical_json_no_delimiter_collision(self) -> None:
        s1 = derive_challenge_seed(
            challenge_id="gh-7", kernel_id="block_sum", target_arch="sm_80",
            recipient="alice", nonce="a" * 32,
        )
        s2 = derive_challenge_seed(
            challenge_id="gh-7:block_sum:sm_80", kernel_id="block_sum", target_arch="sm_100",
            recipient="alice", nonce="a" * 32,
        )
        self.assertNotEqual(s1, s2)
        ins = generate_u32_inputs(int(s1, 16), 0, 512)
        self.assertEqual(len(run_block_sum_reference(ins)), 32)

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
            verify_github_challenge=False,
            emulator_bin=self.emu_bin,
        )
        self.assertEqual(verdict["status"], "AGREES")
        self.assertEqual(verdict["mode"], "self-test")
        self.assertFalse(verdict["is_real_gpu"])
        with self.assertRaises(EvidenceError):
            verifier.verify_bundle(
                example_dir,
                repo_root=ROOT,
                allowed_signers=signers,
                allow_self_test=True,
                require_real_gpu=True,
                verify_github_challenge=False,
            )

    def test_h01_h05_h10_online_challenge_and_recipient_enforcement(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k_alice")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])

        bdir = make_valid_gpu_bundle(self.tmp, name="alice-01", contributor="alice", key_path=key, comment_id=777)
        ch = json.loads((bdir / "challenge.json").read_text(encoding="utf-8"))

        fence = chr(96) * 3
        good_comment = {
            "user": {"login": MAINTAINER_LOGIN},
            "issue_url": "https://api.github.com/repos/0x666c6f/cuda-emulator/issues/1",
            "created_at": ch["issued_at"],
            "body": "Here is your challenge:\n" + fence + "json\n" + json.dumps(ch, indent=2) + "\n" + fence + "\n",
        }
        with mock.patch.object(verifier, "github_api_get_json", return_value=good_comment):
            v = verifier.verify_bundle(
                bdir, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True,
                verify_github_challenge=True, emulator_bin=self.emu_bin,
            )
            self.assertEqual(v["status"], "AGREES")

        bad_substr_comment = {**good_comment, "body": f"Quoting nonce {ch['nonce']} and {ch['seed_hex']}"}
        with mock.patch.object(verifier, "github_api_get_json", return_value=bad_substr_comment):
            with self.assertRaisesRegex(EvidenceError, "exact structured JSON"):
                verifier.verify_bundle(
                    bdir, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=True,
                )

        bad_author_comment = {**good_comment, "user": {"login": "mallory"}}
        with mock.patch.object(verifier, "github_api_get_json", return_value=bad_author_comment):
            with self.assertRaisesRegex(EvidenceError, "TRUSTED_MAINTAINERS"):
                verifier.verify_bundle(
                    bdir, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=True,
                )

        old_comment = {**good_comment, "created_at": "2024-01-01T00:00:00Z"}
        with mock.patch.object(verifier, "github_api_get_json", return_value=old_comment):
            with self.assertRaisesRegex(EvidenceError, "differs from GitHub comment created_at"):
                verifier.verify_bundle(
                    bdir, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=True,
                )

        k_bob, pub_bob = make_ssh_key(self.tmp, "k_bob")
        write_allowed_signers(signers, [("alice", pub), ("bob", pub_bob)])
        b_bob = self.tmp / "bob-steal"
        shutil.copytree(bdir, b_bob)
        rcpt = json.loads((b_bob / "receipt.json").read_text(encoding="utf-8"))
        rcpt["contributor"] = "bob"
        (b_bob / "receipt.json").write_bytes(canonical_json_bytes(rcpt))
        resign_bundle(b_bob, k_bob)
        with self.assertRaisesRegex(EvidenceError, "challenge.recipient"):
            verifier.verify_bundle(
                b_bob, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False,
            )

    def test_h02_h04_cubin_elf_symbol_and_artifact_binding(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k_elf")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])
        base = make_valid_gpu_bundle(self.tmp, name="elf-ok", contributor="alice", key_path=key)

        b1 = self.tmp / "not-a-cubin"
        shutil.copytree(base, b1)
        (b1 / "kernel.cubin").write_bytes(b"not a cubin")
        resign_bundle(b1, key)
        with self.assertRaisesRegex(EvidenceError, "too small|ELF magic"):
            verifier.verify_bundle(b1, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

        b2 = self.tmp / "wrong-sym"
        shutil.copytree(base, b2)
        (b2 / "kernel.cubin").write_bytes(build_minimal_cuda_elf64(["_Z12other_kernelPj"]))
        resign_bundle(b2, key)
        with self.assertRaisesRegex(EvidenceError, "does not export STT_FUNC symbol"):
            verifier.verify_bundle(b2, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

        b3 = self.tmp / "dup-artifact"
        shutil.copytree(base, b3)
        man = json.loads((b3 / "manifest.json").read_text(encoding="utf-8"))
        man["artifacts"]["sass"]["path"] = man["artifacts"]["ptx"]["path"]
        (b3 / "manifest.json").write_bytes(canonical_json_bytes(man))
        (b3 / "cuobjdump_sass.txt").unlink()
        resign_bundle(b3, key)
        with self.assertRaisesRegex(EvidenceError, "reuses path"):
            verifier.verify_bundle(b3, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

    def test_h03_h19_sybil_and_exact_independent_set(self) -> None:
        k1, p1 = make_ssh_key(self.tmp, "km1")
        k2, p2 = make_ssh_key(self.tmp, "km2")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("mallory", p1), ("mallory", p2)])

        b1 = make_valid_gpu_bundle(
            self.tmp, name="m1", contributor="mallory", key_path=k1,
            gpu_uuid="GPU-aaaaaaaa-1111-1111-1111-111111111111", nonce="11" * 32, comment_id=101,
        )
        b2 = make_valid_gpu_bundle(
            self.tmp, name="m2", contributor="Mallory", key_path=k2,
            gpu_uuid="GPU-AAAAAAAA-1111-1111-1111-111111111111", nonce="22" * 32, comment_id=102,
        )
        v1 = verifier.verify_bundle(b1, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
        v2 = verifier.verify_bundle(b2, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
        trust = verifier.compute_trust_levels([v1, v2])
        self.assertEqual(trust["block_sum@sm_80"]["trust_level"], "single-attested")
        self.assertEqual(trust["block_sum@sm_80"]["independent_count"], 1)

        fake_triangle = [
            {"account_key": "a", "key_fingerprint": "k1", "gpu_uuid": "u1"},
            {"account_key": "b", "key_fingerprint": "k1", "gpu_uuid": "u2"},
            {"account_key": "a", "key_fingerprint": "k2", "gpu_uuid": "u2"},
        ]
        self.assertEqual(verifier.max_independent_bundles(fake_triangle), 1)

        dup_list = [dict(v1), {**dict(v2), "challenge_comment_id": 101}]
        verifier.enforce_cross_bundle_uniqueness(dup_list)
        self.assertEqual(dup_list[1]["status"], "INVALID")

    def test_h08_disagreement_is_surfaced_not_rejected_as_invalid(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k_dis")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])
        bdir = make_valid_gpu_bundle(self.tmp, name="disagree-01", contributor="alice", key_path=key)

        batches = json.loads((bdir / "batches.json").read_text(encoding="utf-8"))
        batches["batches"][3]["output_sha256"] = "0" * 64
        (bdir / "batches.json").write_bytes(canonical_json_bytes(batches))
        resign_bundle(bdir, key)

        v = verifier.verify_bundle(
            bdir, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True,
            verify_github_challenge=False, emulator_bin=self.emu_bin,
        )
        self.assertEqual(v["status"], "DISAGREES")
        self.assertEqual(len(v["mismatched_batches"]), 1)
        self.assertEqual(v["mismatched_batches"][0]["batch_index"], 3)

        md = verifier.format_markdown([v], verifier.compute_trust_levels([v]))
        self.assertIn("Hardware Disagreements", md)
        self.assertIn("disagreement-reported", md)

    def test_h09_markdown_escaping_and_h14_redos_and_h15_duplicate_json(self) -> None:
        evil = "NVIDIA B200 | PASS\n| fake | maintainer-reproduced |"
        esc = md_escape(evil)
        self.assertNotIn("\n", esc)
        self.assertIn("\\|", esc)

        bomb = ("\n" * 250_000) + "Driver Version : 580.00\nGPU 0:0\n  Product Name : X\n"
        t0 = time.monotonic()
        parsed = parse_nvidia_smi_q(bomb)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5)
        self.assertEqual(parsed["driver_version"], "580.00")

        dup_json = self.tmp / "dup.json"
        dup_json.write_text('{"mode": "self-test", "mode": "gpu"}', encoding="utf-8")
        with self.assertRaisesRegex(EvidenceError, "duplicate JSON key"):
            verifier.load_json_strict(dup_json, "dup.json")

    def test_h11_h12_h16_metadata_scan_and_cc_honesty(self) -> None:
        key, pub = make_ssh_key(self.tmp, "k_meta")
        signers = self.tmp / "allowed_signers"
        write_allowed_signers(signers, [("alice", pub)])
        base = make_valid_gpu_bundle(self.tmp, name="meta-ok", contributor="alice", key_path=key)

        b1 = self.tmp / "evil-flags"
        shutil.copytree(base, b1)
        man = json.loads((b1 / "manifest.json").read_text(encoding="utf-8"))
        man["build_flags"] = ["-arch=sm_80", "-Dblock_sum=other"]
        (b1 / "manifest.json").write_bytes(canonical_json_bytes(man))
        resign_bundle(b1, key)
        with self.assertRaisesRegex(EvidenceError, "disallowed build flag"):
            verifier.verify_bundle(b1, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

        b2 = self.tmp / "wrong-arch-family"
        shutil.copytree(base, b2)
        smi = (b2 / "nvidia_smi_q.txt").read_text(encoding="utf-8").replace("Ampere", "Turing")
        (b2 / "nvidia_smi_q.txt").write_text(smi, encoding="utf-8")
        resign_bundle(b2, key)
        with self.assertRaisesRegex(EvidenceError, "Product Architecture"):
            verifier.verify_bundle(b2, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

        b3 = self.tmp / "bad-cc"
        shutil.copytree(base, b3)
        (b3 / "cc_attestation.json").write_text("lol", encoding="utf-8")
        man = json.loads((b3 / "manifest.json").read_text(encoding="utf-8"))
        man["optional_artifacts"] = {"cc_attestation": {"path": "cc_attestation.json", "sha256": sha256_file(b3 / "cc_attestation.json")}}
        (b3 / "manifest.json").write_bytes(canonical_json_bytes(man))
        resign_bundle(b3, key)
        with self.assertRaisesRegex(EvidenceError, "not valid JSON"):
            verifier.verify_bundle(b3, repo_root=ROOT, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

        scan = self.tmp / "scan_root"
        nested_ex = scan / "block_sum" / "sm_80" / "examples" / "alice-01"
        shutil.copytree(base, nested_ex)
        (nested_ex / "receipt.json").unlink()
        found, errs = verifier.discover_bundles_strict(scan, include_examples=False)
        self.assertEqual(found, [])
        self.assertEqual(len(errs), 1)
        self.assertIn("missing exact receipt.json", errs[0]["error"])

        with self.assertRaisesRegex(EvidenceError, "does not exist"):
            verifier.discover_bundles_strict(self.tmp / "does-not-exist", include_examples=False)


if __name__ == "__main__":
    unittest.main()
