"""Comprehensive unit and adversarial tests for the hardware evidence protocol."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.hw_evidence import (
    EXIT_DISAGREES,
    EXIT_INVALID,
    EXIT_OK,
    MAINTAINER_LOGIN,
    MAINTAINER_USER_ID,
    SCHEMA_VERSION,
    SIGNING_NAMESPACE,
)
from tools.hw_evidence.common import (
    EM_CUDA,
    ELFCLASS64,
    ELFDATA2LSB,
    KERNELS,
    SHT_PROGBITS,
    SHT_SYMTAB,
    STT_FUNC,
    EvidenceError,
    canonical_json_bytes,
    check_cubin_elf,
    compute_expected_batches,
    derive_challenge_seed,
    format_redacted_nvidia_smi_q,
    md_escape,
    parse_nvidia_smi_q,
    sha256_bytes,
    sha256_file,
)
import tools.hw_evidence_harness as harness
import tools.hw_evidence_verify as verifier


def make_valid_cubin(symbol: str = "_Z9block_sumPKjPj", sm_num: int = 80, *, include_text: bool = True, extra_symtab: bool = False) -> bytes:
    """Build a minimal valid 64-bit little-endian EM_CUDA ELF cubin for tests."""
    shstr = b"\x00.shstrtab\x00.strtab\x00.symtab\x00" + f".text.{symbol}".encode("ascii") + b"\x00"
    strtab = b"\x00" + symbol.encode("ascii") + b"\x00"
    text_code = b"\x00" * 64

    sym_null = b"\x00" * 24
    sym_func = struct.pack("<IBBHQQ", 1, (1 << 4) | STT_FUNC, 0, 4, 0, len(text_code))
    symtab = sym_null + sym_func

    off_shstr = 64
    off_str = off_shstr + len(shstr)
    off_sym = off_str + len(strtab)
    off_text = off_sym + len(symtab)
    off_shdrs = off_text + len(text_code)

    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, off_shstr, len(shstr), 0, 0, 1, 0)
    sh_str = struct.pack("<IIQQQQIIQQ", 11, 3, 0, 0, off_str, len(strtab), 0, 0, 1, 0)
    sh_sym = struct.pack("<IIQQQQIIQQ", 19, SHT_SYMTAB, 0, 0, off_sym, len(symtab), 2, 1, 8, 24)
    text_name_off = 27
    sh_text = struct.pack(
        "<IIQQQQIIQQ",
        text_name_off,
        SHT_PROGBITS if include_text else 8,
        6,
        0,
        off_text,
        len(text_code) if include_text else 0,
        0,
        0,
        16,
        0,
    )
    shdrs = [sh_null, sh_shstr, sh_str, sh_sym, sh_text]
    if extra_symtab:
        shdrs.append(sh_sym)

    e_flags = 0x06000004 | ((sm_num & 0xFF) << 8)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF" + bytes([ELFCLASS64, ELFDATA2LSB, 1]) + b"\x00" * 9,
        2,
        EM_CUDA,
        1,
        0,
        0,
        off_shdrs,
        e_flags,
        64,
        0,
        0,
        64,
        len(shdrs),
        1,
    )
    return ehdr + shstr + strtab + symtab + text_code + b"".join(shdrs)


def make_ssh_keypair(tmp: Path, name: str, key_type: str = "ed25519") -> tuple[Path, str]:
    priv = tmp / f"{name}_key"
    cmd = ["ssh-keygen", "-t", key_type, "-N", "", "-f", str(priv), "-q"]
    if key_type == "ecdsa":
        cmd.extend(["-b", "384"])
    subprocess.run(cmd, check=True)
    pub = priv.with_suffix(".pub").read_text(encoding="utf-8").strip()
    parts = pub.split()
    return priv, f"{parts[0]} {parts[1]}"


def sign_bundle(bundle_dir: Path, priv_key: Path) -> None:
    sig = bundle_dir / "receipt.json.sig"
    if sig.exists():
        sig.unlink()
    subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(priv_key), "-n", SIGNING_NAMESPACE, str(bundle_dir / "receipt.json")],
        check=True,
        capture_output=True,
    )


def resign_receipt(bundle_dir: Path, priv_key: Path) -> None:
    receipt = json.loads((bundle_dir / "receipt.json").read_text(encoding="utf-8"))
    receipt["manifest_sha256"] = sha256_file(bundle_dir / "manifest.json")
    receipt["challenge_sha256"] = sha256_file(bundle_dir / "challenge.json")
    receipt["batches_sha256"] = sha256_file(bundle_dir / "batches.json")
    (bundle_dir / "receipt.json").write_bytes(canonical_json_bytes(receipt))
    sign_bundle(bundle_dir, priv_key)


def build_gpu_bundle(
    bundle_dir: Path,
    *,
    contributor: str,
    priv_key: Path,
    target_arch: str = "sm_80",
    toolkit: str = "13.0.88",
    challenge_id: str = "gh-100-01",
    comment_id: int = 9001,
    gpu_uuid: str = "GPU-11111111-2222-3333-4444-555555555555",
    product_name: str = "NVIDIA A100-SXM4-80GB",
    product_arch: str = "Ampere",
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    submitted_at: datetime | None = None,
    cubin_bytes: bytes | None = None,
    corrupt_batch0: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    iss = issued_at or (now - timedelta(minutes=5))
    exp = expires_at or (now + timedelta(days=7))
    sub = submitted_at or now
    sm_num = int(target_arch.replace("sm_", "").rstrip("af"))
    major, minor = sm_num // 10, sm_num % 10
    spec = KERNELS["block_sum"]
    nonce = sha256_bytes(f"{challenge_id}:{contributor}:{gpu_uuid}".encode())[:64]
    seed_hex = derive_challenge_seed(
        challenge_id=challenge_id,
        kernel_id="block_sum",
        target_arch=target_arch,
        recipient=contributor,
        nonce=nonce,
    )
    challenge = {
        "schema": SCHEMA_VERSION,
        "challenge_id": challenge_id,
        "source": "github-issue-comment",
        "issued_by": MAINTAINER_LOGIN,
        "recipient": contributor.lower(),
        "issued_at": iss.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expires_at": exp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kernel_id": "block_sum",
        "target_arch": target_arch,
        "nonce": nonce,
        "seed_hex": seed_hex,
    }
    (bundle_dir / "challenge.json").write_bytes(canonical_json_bytes(challenge))

    ptx = f".version 8.5\n.target {target_arch}\n.address_size 64\n.visible .entry {spec['symbol']}() {{ ret; }}\n"
    (bundle_dir / "kernel.ptx").write_text(ptx, encoding="utf-8")

    cubin = cubin_bytes if cubin_bytes is not None else make_valid_cubin(spec["symbol"], sm_num)
    (bundle_dir / "kernel.cubin").write_bytes(cubin)

    sass = (
        f"Fatbin elf code:\n\tcode for sm_{major}{minor}\n"
        f"\t\tFunction : {spec['symbol']}\n"
        "        /*0000*/                   EXIT ;\n"
    )
    (bundle_dir / "cuobjdump_sass.txt").write_text(sass, encoding="utf-8")

    smi = (
        "Driver Version                            : 580.196.11\n"
        "Attached GPUs                             : 1\n"
        "GPU 00000000:01:00.0\n"
        f"    Product Name                          : {product_name}\n"
        f"    Product Architecture                  : {product_arch}\n"
        f"    GPU UUID                              : {gpu_uuid}\n"
        "    VBIOS Version                         : 92.00.00.00.01\n"
    )
    (bundle_dir / "nvidia_smi_q.txt").write_text(smi, encoding="utf-8")

    dev_props = {
        "device_index": 0,
        "name": product_name,
        "uuid": gpu_uuid,
        "major": major,
        "minor": minor,
        "multi_processor_count": 108,
        "total_global_mem": 80 * 1024 * 1024 * 1024,
        "shared_mem_per_block": 49152,
        "warp_size": 32,
        "pci_bus_id": 1,
        "pci_device_id": 0,
        "cuda_driver_version": 13000,
        "cuda_runtime_version": 13000,
    }
    (bundle_dir / "device_props.json").write_bytes(canonical_json_bytes(dev_props))

    batch_rows = compute_expected_batches("block_sum", seed_hex, 16)
    for row in batch_rows:
        row["elapsed_ms"] = 0.05
    if corrupt_batch0:
        bad_bytes = b"\x00" * 32
        batch_rows[0]["output_sha256"] = sha256_bytes(bad_bytes)
        batch_rows[0]["output_hex"] = bad_bytes.hex()

    batches_doc = {
        "schema": SCHEMA_VERSION,
        "kernel_id": "block_sum",
        "seed_hex": seed_hex,
        "prng": "splitmix64",
        "batch_count": len(batch_rows),
        "input_dtype": "uint32",
        "input_count": 512,
        "output_dtype": "uint32",
        "output_count": 8,
        "batches": batch_rows,
    }
    (bundle_dir / "batches.json").write_bytes(canonical_json_bytes(batches_doc))

    artifacts = {}
    for k, rel in (
        ("ptx", "kernel.ptx"),
        ("cubin", "kernel.cubin"),
        ("sass", "cuobjdump_sass.txt"),
        ("nvidia_smi", "nvidia_smi_q.txt"),
        ("device_props", "device_props.json"),
        ("batches", "batches.json"),
        ("challenge", "challenge.json"),
    ):
        artifacts[k] = {"path": rel, "sha256": sha256_file(bundle_dir / rel)}

    head_sha = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    manifest = {
        "schema": SCHEMA_VERSION,
        "mode": "gpu",
        "is_real_gpu": True,
        "kernel_id": "block_sum",
        "symbol": spec["symbol"],
        "source": {
            "path": spec["source_path"],
            "sha256": sha256_file(repo_root / spec["source_path"]),
        },
        "emulator_commit": head_sha,
        "cuda_toolkit_version": toolkit,
        "target_arch": target_arch,
        "build_flags": [f"-arch={target_arch}", "-O2"],
        "launch": {"grid": [8, 1, 1], "block": [64, 1, 1], "shared_bytes": 8},
        "hardware": {
            "product_name": product_name,
            "gpu_uuid": gpu_uuid,
            "vbios_version": "92.00.00.00.01",
            "driver_version": "580.196.11",
        },
        "artifacts": artifacts,
    }
    (bundle_dir / "manifest.json").write_bytes(canonical_json_bytes(manifest))

    receipt = {
        "schema": SCHEMA_VERSION,
        "mode": "gpu",
        "is_real_gpu": True,
        "contributor": contributor.lower(),
        "kernel_id": "block_sum",
        "target_arch": target_arch,
        "submitted_at": sub.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "challenge_comment_id": comment_id,
        "manifest_sha256": sha256_file(bundle_dir / "manifest.json"),
        "challenge_sha256": sha256_file(bundle_dir / "challenge.json"),
        "batches_sha256": sha256_file(bundle_dir / "batches.json"),
    }
    (bundle_dir / "receipt.json").write_bytes(canonical_json_bytes(receipt))
    sign_bundle(bundle_dir, priv_key)
    return challenge


class HardwareEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        verifier.clear_api_cache()
        self.emu_bin = Path(os.environ["HW_EMU_BIN"]) if os.environ.get("HW_EMU_BIN") else None

    def _make_fake_repo(self, tmp: Path, pins: dict | None = None, accepted: dict | None = None) -> Path:
        repo = tmp / "repo"
        (repo / "examples" / "quickstart").mkdir(parents=True)
        shutil.copyfile(REPO_ROOT / "examples/quickstart/block_sum.cu", repo / "examples/quickstart/block_sum.cu")
        (repo / "tools" / "hw_evidence").mkdir(parents=True)
        if pins is not None:
            (repo / "tools" / "hw_evidence" / "canonical_cubins.json").write_bytes(canonical_json_bytes(pins))
        if accepted is not None:
            (repo / "tools" / "hw_evidence" / "accepted_bundles.json").write_bytes(canonical_json_bytes(accepted))
        return repo

    def test_self_test_example_and_require_real_gpu(self) -> None:
        ex = REPO_ROOT / "evidence/hardware/examples/block_sum-self-test"
        signers = REPO_ROOT / "evidence/hardware/examples/self-test-allowed-signers"
        rc = verifier.main([
            str(ex),
            "--repo-root", str(REPO_ROOT),
            "--allowed-signers", str(signers),
            "--allow-self-test",
            "--offline-no-github",
            "--no-live-expiry",
            *(["--emulator-bin", str(self.emu_bin)] if self.emu_bin else []),
        ])
        self.assertEqual(rc, EXIT_OK)

        rc_gpu = verifier.main([
            str(ex),
            "--repo-root", str(REPO_ROOT),
            "--allowed-signers", str(signers),
            "--require-real-gpu",
            "--offline-no-github",
            "--no-live-expiry",
        ])
        self.assertEqual(rc_gpu, EXIT_INVALID)

    def test_hash_binding_every_file_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv, pub = make_ssh_keypair(tmp, "alice")
            signers = tmp / "signers"
            signers.write_text(f'alice namespaces="{SIGNING_NAMESPACE}" {pub}\n', encoding="utf-8")
            cubin = make_valid_cubin("_Z9block_sumPKjPj", 80)
            repo = self._make_fake_repo(tmp, pins={"block_sum@sm_80@13.0.88": sha256_bytes(cubin)})
            bdir = tmp / "alice-01"
            build_gpu_bundle(bdir, contributor="alice", priv_key=priv, cubin_bytes=cubin, repo_root=repo)

            v = verifier.verify_bundle(
                bdir, repo_root=repo, allowed_signers=signers, require_real_gpu=True,
                verify_github_challenge=False, emulator_bin=self.emu_bin,
            )
            self.assertEqual(v["status"], "AGREES")
            self.assertTrue(v["cubin_verified"])

            for fname in ("manifest.json", "challenge.json", "batches.json", "kernel.ptx", "kernel.cubin",
                          "cuobjdump_sass.txt", "nvidia_smi_q.txt", "device_props.json"):
                copy_dir = tmp / f"tamper_{fname}"
                shutil.copytree(bdir, copy_dir)
                p = copy_dir / fname
                p.write_bytes(p.read_bytes() + b" ")
                with self.assertRaises(EvidenceError, msg=f"tampering {fname} should fail"):
                    verifier.verify_bundle(copy_dir, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

            extra_dir = tmp / "extra_file"
            shutil.copytree(bdir, extra_dir)
            (extra_dir / "sneaky.txt").write_text("hi", encoding="utf-8")
            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(extra_dir, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

            noncanon = tmp / "noncanon"
            shutil.copytree(bdir, noncanon)
            shutil.copyfile(noncanon / "batches.json", noncanon / "other.json")
            m = json.loads((noncanon / "manifest.json").read_text(encoding="utf-8"))
            m["artifacts"]["batches"]["path"] = "other.json"
            (noncanon / "manifest.json").write_bytes(canonical_json_bytes(m))
            resign_receipt(noncanon, priv)
            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(noncanon, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

            (repo / "examples/quickstart/block_sum.cu").write_text("// modified\n", encoding="utf-8")
            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(bdir, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

    def test_elf_cubin_checks_and_bounds(self) -> None:
        sym = "_Z9block_sumPKjPj"
        good = make_valid_cubin(sym, 90)
        check_cubin_elf(good, sym, "sm_90")

        sm80 = make_valid_cubin(sym, 80)
        with self.assertRaises(EvidenceError):
            check_cubin_elf(sm80, sym, "sm_90")

        no_text = make_valid_cubin(sym, 90, include_text=False)
        with self.assertRaises(EvidenceError):
            check_cubin_elf(no_text, sym, "sm_90")

        dup_sym = make_valid_cubin(sym, 90, extra_symtab=True)
        with self.assertRaises(EvidenceError):
            check_cubin_elf(dup_sym, sym, "sm_90")

    def test_cubin_pinning_and_trust_levels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv1, pub1 = make_ssh_keypair(tmp, "alice")
            priv2, pub2 = make_ssh_keypair(tmp, "bob")
            signers = tmp / "signers"
            signers.write_text(
                f'alice namespaces="{SIGNING_NAMESPACE}" {pub1}\nbob namespaces="{SIGNING_NAMESPACE}" {pub2}\n',
                encoding="utf-8",
            )
            cubin_a = make_valid_cubin("_Z9block_sumPKjPj", 90)
            cubin_b = make_valid_cubin("_Z9block_sumPKjPj", 90) + b"\x00"
            repo = self._make_fake_repo(tmp, pins={"block_sum@sm_90@13.0.88": sha256_bytes(cubin_a)})

            bad_pin = tmp / "alice-bad"
            build_gpu_bundle(bad_pin, contributor="alice", priv_key=priv1, target_arch="sm_90", product_arch="Hopper", cubin_bytes=cubin_b, repo_root=repo)
            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(bad_pin, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

            unp = tmp / "alice-unpinned"
            build_gpu_bundle(unp, contributor="alice", priv_key=priv1, target_arch="sm_90", product_arch="Hopper", toolkit="13.9.99", cubin_bytes=cubin_b, repo_root=repo)
            v_unp = verifier.verify_bundle(unp, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
            self.assertEqual(v_unp["status"], "AGREES")
            self.assertFalse(v_unp["cubin_verified"])
            trust_unp = verifier.compute_trust_levels([v_unp])
            self.assertEqual(trust_unp["block_sum@sm_90"]["trust_level"], "unverified-cubin")

            b1 = tmp / "alice-01"
            b2 = tmp / "bob-01"
            build_gpu_bundle(b1, contributor="alice", priv_key=priv1, target_arch="sm_90", product_arch="Hopper", challenge_id="gh-1", comment_id=1, gpu_uuid="GPU-11111111-2222-3333-4444-555555555555", cubin_bytes=cubin_a, repo_root=repo)
            build_gpu_bundle(b2, contributor="bob", priv_key=priv2, target_arch="sm_90", product_arch="Hopper", challenge_id="gh-2", comment_id=2, gpu_uuid="GPU-22222222-2222-3333-4444-555555555555", cubin_bytes=cubin_a, repo_root=repo)
            v1 = verifier.verify_bundle(b1, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
            v2 = verifier.verify_bundle(b2, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
            trust2 = verifier.compute_trust_levels([v1, v2])
            self.assertEqual(trust2["block_sum@sm_90"]["trust_level"], "multi-account-self-reported")

            b_dis = tmp / "bob-dis"
            build_gpu_bundle(b_dis, contributor="bob", priv_key=priv2, target_arch="sm_90", product_arch="Hopper", challenge_id="gh-3", comment_id=3, gpu_uuid="GPU-33333333-2222-3333-4444-555555555555", cubin_bytes=cubin_a, corrupt_batch0=True, repo_root=repo)
            v_dis = verifier.verify_bundle(b_dis, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
            self.assertEqual(v_dis["status"], "DISAGREES")
            self.assertIn("bundle_hex", v_dis["mismatched_batches"][0])
            trust_after_dis = verifier.compute_trust_levels([v1, v2, v_dis])
            self.assertEqual(trust_after_dis["block_sum@sm_90"]["trust_level"], "multi-account-self-reported")
            self.assertEqual(trust_after_dis["block_sum@sm_90"]["unconfirmed_disagrees"], 1)

    def test_live_expiry_and_accepted_registry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv, pub = make_ssh_keypair(tmp, "alice")
            signers = tmp / "signers"
            signers.write_text(f'alice namespaces="{SIGNING_NAMESPACE}" {pub}\n', encoding="utf-8")
            cubin = make_valid_cubin("_Z9block_sumPKjPj", 80)
            repo = self._make_fake_repo(tmp, pins={"block_sum@sm_80@13.0.88": sha256_bytes(cubin)})

            old_iss = datetime(2026, 1, 5, 12, 0, tzinfo=timezone.utc)
            old_exp = datetime(2026, 1, 12, 12, 0, tzinfo=timezone.utc)
            old_sub = datetime(2026, 1, 6, 12, 0, tzinfo=timezone.utc)
            bdir = tmp / "alice-old"
            build_gpu_bundle(
                bdir, contributor="alice", priv_key=priv, cubin_bytes=cubin,
                issued_at=old_iss, expires_at=old_exp, submitted_at=old_sub,
                challenge_id="gh-old-1", comment_id=501, repo_root=repo,
            )

            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(bdir, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)

            src_sha = sha256_file(repo / "examples/quickstart/block_sum.cu")
            rec = {
                "receipt_sha256": sha256_file(bdir / "receipt.json"),
                "contributor": "alice",
                "account_key": "ghid:12345",
                "key_fingerprint": "SHA256:testfp",
                "source_sha256": src_sha,
            }
            (repo / "examples/quickstart/block_sum.cu").write_text("// harmless comment\n", encoding="utf-8")
            v = verifier.verify_bundle(
                bdir, repo_root=repo, allowed_signers=None, require_real_gpu=True,
                verify_github_challenge=True, accepted_record=rec,
            )
            self.assertEqual(v["status"], "AGREES")

            registry = {"bundles": {}, "redeemed_challenge_ids": {"gh-old-1": "block_sum/sm_80/alice-old"}, "redeemed_comment_ids": {}}
            bdir2 = tmp / "alice-replay"
            shutil.copyfile(REPO_ROOT / "examples/quickstart/block_sum.cu", repo / "examples/quickstart/block_sum.cu")
            build_gpu_bundle(bdir2, contributor="alice", priv_key=priv, cubin_bytes=cubin, challenge_id="gh-old-1", comment_id=502, repo_root=repo)
            with self.assertRaises(EvidenceError):
                verifier.verify_bundle(
                    bdir2, repo_root=repo, allowed_signers=signers, require_real_gpu=True,
                    verify_github_challenge=False, accepted_registry=registry,
                )

    def test_main_exit_codes_layout_base_diff_and_crash_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv, pub = make_ssh_keypair(tmp, "alice")
            signers = tmp / "signers"
            signers.write_text(f'alice namespaces="{SIGNING_NAMESPACE}" {pub}\n', encoding="utf-8")
            cubin = make_valid_cubin("_Z9block_sumPKjPj", 80)
            repo = self._make_fake_repo(tmp, pins={"block_sum@sm_80@13.0.88": sha256_bytes(cubin)})

            scan = tmp / "evidence/hardware"
            base_scan = tmp / "base/evidence/hardware"
            (scan / "block_sum/sm_80").mkdir(parents=True)
            base_scan.mkdir(parents=True)
            (scan / "README.md").write_text("ok\n", encoding="utf-8")
            (base_scan / "README.md").write_text("ok\n", encoding="utf-8")

            build_gpu_bundle(scan / "block_sum/sm_80/alice-01", contributor="alice", priv_key=priv, cubin_bytes=cubin, corrupt_batch0=True, repo_root=repo)
            jout = tmp / "report.json"
            rc = verifier.main([
                "--scan", str(scan), "--base-scan", str(base_scan),
                "--repo-root", str(repo), "--allowed-signers", str(signers),
                "--require-real-gpu", "--offline-no-github",
                "--json-out", str(jout), "--markdown-out", str(tmp / "report.md"),
            ])
            self.assertEqual(rc, EXIT_DISAGREES)
            rep = json.loads(jout.read_text(encoding="utf-8"))
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["has_disagreements"])

            (scan / ".gitattributes").write_text("* text eol=crlf\n", encoding="utf-8")
            rc_attr = verifier.main([
                "--scan", str(scan), "--repo-root", str(repo), "--allowed-signers", str(signers),
                "--require-real-gpu", "--offline-no-github", "--markdown-out", str(tmp / "r2.md"),
            ])
            self.assertEqual(rc_attr, EXIT_INVALID)
            (scan / ".gitattributes").unlink()

            build_gpu_bundle(scan / "block_sum/sm_80/alice-01", contributor="alice", priv_key=priv, cubin_bytes=cubin, corrupt_batch0=False, repo_root=repo)
            bad_b = scan / "block_sum/sm_80/alice-crash"
            bad_b.mkdir(parents=True)
            (bad_b / "receipt.json").write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
            jout3 = tmp / "r3.json"
            rc_iso = verifier.main([
                "--scan", str(scan), "--repo-root", str(repo), "--allowed-signers", str(signers),
                "--require-real-gpu", "--offline-no-github", "--json-out", str(jout3), "--markdown-out", str(tmp / "r3.md"),
            ])
            self.assertEqual(rc_iso, EXIT_INVALID)
            rep3 = json.loads(jout3.read_text(encoding="utf-8"))
            statuses = {Path(r["bundle"]).name: r["status"] for r in rep3["results"]}
            self.assertEqual(statuses["alice-01"], "AGREES")
            self.assertEqual(statuses["alice-crash"], "INVALID")
            shutil.rmtree(bad_b)

            shutil.copytree(scan / "block_sum/sm_80/alice-01", base_scan / "block_sum/sm_80/alice-01")
            shutil.rmtree(scan / "block_sum/sm_80/alice-01")
            rc_del = verifier.main([
                "--scan", str(scan), "--base-scan", str(base_scan),
                "--repo-root", str(repo), "--allowed-signers", str(signers),
                "--require-real-gpu", "--offline-no-github", "--markdown-out", str(tmp / "r4.md"),
            ])
            self.assertEqual(rc_del, EXIT_INVALID)

            sym_scan = tmp / "sym_evidence"
            sym_scan.symlink_to(base_scan)
            rc_sym = verifier.main([
                "--scan", str(sym_scan), "--repo-root", str(repo), "--allowed-signers", str(signers),
                "--require-real-gpu", "--offline-no-github", "--markdown-out", str(tmp / "r5.md"),
            ])
            self.assertEqual(rc_sym, EXIT_INVALID)

    def test_redirect_handler_caching_and_maintainer_id(self) -> None:
        handler = verifier._SafeApiRedirectHandler()
        orig = urllib.request.Request("https://api.github.com/users/alice", headers={"Authorization": "Bearer SECRET"})
        r1 = handler.redirect_request(orig, None, 302, "Found", {}, "https://evil.example/x")
        self.assertIsNone(r1.get_header("Authorization"))
        r2 = handler.redirect_request(orig, None, 302, "Found", {}, "http://api.github.com/users/alice")
        self.assertIsNone(r2.get_header("Authorization"))
        r3 = handler.redirect_request(orig, None, 302, "Found", {}, "https://api.github.com/users/alice2")
        self.assertEqual(r3.get_header("Authorization"), "Bearer SECRET")

        fake_comment = {
            "user": {"login": MAINTAINER_LOGIN, "id": 99999999},
            "created_at": "2027-01-01T12:00:00Z",
            "body": "```json\n{}\n```",
        }
        with mock.patch.object(verifier, "github_api_get_json", return_value=fake_comment):
            with self.assertRaises(EvidenceError):
                verifier.verify_github_challenge_online({"issued_by": MAINTAINER_LOGIN, "issued_at": "2027-01-01T12:00:00Z"}, 1, "0x666c6f/cuda-emulator")

        ch = {"issued_by": MAINTAINER_LOGIN, "issued_at": "2027-01-01T12:00:00Z", "k": "v"}
        good_comment = {
            "user": {"login": MAINTAINER_LOGIN, "id": MAINTAINER_USER_ID},
            "created_at": "2027-01-01T12:10:00Z",
            "body": "  ~~~json\n" + json.dumps(ch) + "\n  ~~~",
        }
        with mock.patch.object(verifier, "github_api_get_json", return_value=good_comment):
            verifier.verify_github_challenge_online(ch, 2, "0x666c6f/cuda-emulator")

        class BadResp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, n=-1): return b"\xff\xfe\x80"

        verifier.clear_api_cache()
        with mock.patch.object(verifier._API_OPENER, "open", return_value=BadResp()):
            with self.assertRaises(EvidenceError):
                verifier.github_api_get_json("https://api.github.com/users/badbytes")

    def test_nvidia_smi_redaction_and_parsing(self) -> None:
        raw = (
            "Driver Version                            : 580.196.11\n"
            "Attached GPUs                             : 1\n"
            "GPU 0000000F:01:00.0\n"
            "    Product Name                          : NVIDIA GB10\n"
            "    Product Architecture                  : Blackwell\n"
            "    Serial Number                         : 1234567890SECRET\n"
            "    GPU UUID                              : GPU-d758c5fa-91a2-ce09-b199-84e7da202b8b\n"
            "    VBIOS Version                         : 96.00.00.00.01\n"
            "    Processes\n"
            "        Process ID                        : 4242\n"
            "            Name                          : /home/secret/train.py\n"
        )
        redacted = format_redacted_nvidia_smi_q(raw)
        self.assertNotIn("1234567890SECRET", redacted)
        self.assertNotIn("train.py", redacted)
        self.assertNotIn("4242", redacted)
        parsed = parse_nvidia_smi_q(redacted)
        self.assertEqual(len(parsed["gpus"]), 1)
        self.assertEqual(parsed["gpus"][0]["product_architecture"], "Blackwell")

        two_gpus = redacted + "  GPU 00000000:02:00.0\n    Product Name : Fake\n"
        self.assertEqual(len(parse_nvidia_smi_q(two_gpus)["gpus"]), 2)

    def test_ecdsa_p384_md_escape_and_independence_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv, pub = make_ssh_keypair(tmp, "p384", key_type="ecdsa")
            signers = tmp / "signers"
            signers.write_text(f'alice namespaces="{SIGNING_NAMESPACE}" {pub}\n', encoding="utf-8")
            cubin = make_valid_cubin("_Z9block_sumPKjPj", 80)
            repo = self._make_fake_repo(tmp, pins={"block_sum@sm_80@13.0.88": sha256_bytes(cubin)})
            bdir = tmp / "alice-p384"
            build_gpu_bundle(bdir, contributor="alice", priv_key=priv, cubin_bytes=cubin, repo_root=repo)
            v = verifier.verify_bundle(bdir, repo_root=repo, allowed_signers=signers, require_real_gpu=True, verify_github_challenge=False)
            self.assertEqual(v["status"], "AGREES")

        esc = md_escape("~~strike~~ | `code`\n::error::boom")
        self.assertIn("\\~\\~", esc)
        self.assertNotIn("\n", esc)

        items = [
            {"account_key": f"ghid:{i}", "key_fingerprint": f"SHA256:k{i}", "gpu_uuid": f"gpu-{i}"}
            for i in range(40)
            for _ in range(10)
        ]
        t0 = time.monotonic()
        res = verifier.max_independent_bundles(items)
        elapsed = time.monotonic() - t0
        self.assertEqual(res, 40)
        self.assertLess(elapsed, 0.5)

    def test_compiled_emu_runner_kernel_flag(self) -> None:
        if self.emu_bin is None:
            self.skipTest("HW_EMU_BIN not set")
        with tempfile.TemporaryDirectory() as td:
            bad = subprocess.run(
                [str(self.emu_bin), "--kernel", "block_max", "--seed", "0123456789abcdef", "--batches", "1", "--out-dir", td],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
