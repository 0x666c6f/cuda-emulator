#!/usr/bin/env python3
"""Zero-trust CI verifier for cuda-emulator hardware validation evidence bundles."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from tools.hw_evidence import MAINTAINER_LOGIN, SIGNING_NAMESPACE
from tools.hw_evidence.common import (
    GIT_SHA_RE,
    GPU_UUID_RE,
    KERNELS,
    LOGIN_RE,
    SEED_HEX_RE,
    SELF_TEST_SENTINEL,
    SHA256_RE,
    EvidenceError,
    check_exact_keys,
    check_safe_relpath,
    check_sass_consistency,
    check_schema_version,
    compute_expected_batches,
    derive_challenge_seed,
    need,
    parse_iso8601,
    parse_nvidia_smi_q,
    parse_target_arch,
    sha256_bytes,
    sha256_file,
)


def load_json_strict(path: Path, label: str) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvidenceError(f"cannot read {label}: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"{label} is not valid JSON: {exc}") from exc


def fetch_github_keys(login: str) -> list[str]:
    """Fetch published SSH public keys (authentication + signing) for a GitHub user."""
    need(LOGIN_RE.fullmatch(login) is not None, f"invalid GitHub login: {login!r}")
    keys: list[str] = []
    headers = {"User-Agent": "cuda-emulator-hw-evidence-verifier"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_url = f"https://api.github.com/users/{login}/ssh_signing_keys"
    try:
        req = urllib.request.Request(api_url, headers={**headers, "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                for item in data:
                    k = item.get("key") if isinstance(item, dict) else None
                    if isinstance(k, str) and k.strip():
                        keys.append(k.strip())
    except urllib.error.URLError:
        pass

    keys_url = f"https://github.com/{login}.keys"
    try:
        req = urllib.request.Request(keys_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            for line in resp.read().decode("utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    keys.append(line)
    except urllib.error.URLError as exc:
        if not keys:
            raise EvidenceError(f"failed to fetch GitHub keys for {login}: {exc}") from exc

    deduped = list(dict.fromkeys(keys))
    need(bool(deduped), f"no public SSH keys found on GitHub for user {login!r}")
    return deduped


def ssh_key_fingerprint(pubkey_line: str) -> str:
    res = subprocess.run(
        ["ssh-keygen", "-lf", "-"],
        input=pubkey_line.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    parts = res.stdout.decode("utf-8").strip().split()
    need(len(parts) >= 2, f"unexpected ssh-keygen -lf output: {res.stdout!r}")
    return parts[1]


def verify_ssh_signature(
    receipt_path: Path,
    sig_path: Path,
    principal: str,
    allowed_signers_file: Path | None,
) -> str:
    """Verify receipt.json.sig against allowed_signers or live GitHub keys. Returns verified key fingerprint."""
    need(sig_path.is_file(), f"missing signature file: {sig_path.name}")
    need(not sig_path.is_symlink(), f"signature file must not be a symlink: {sig_path.name}")
    need(LOGIN_RE.fullmatch(principal) is not None, f"invalid signer principal: {principal!r}")

    with tempfile.TemporaryDirectory(prefix="hw-sig-") as td:
        tmp = Path(td)
        if allowed_signers_file is not None:
            signers_path = allowed_signers_file
            candidate_keys: list[str] = []
            for line in signers_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if parts[0] == principal and len(parts) >= 3:
                    key_idx = 1
                    while key_idx < len(parts) and not parts[key_idx].startswith(("ssh-", "ecdsa-", "sk-")):
                        key_idx += 1
                    if key_idx + 1 < len(parts):
                        candidate_keys.append(f"{parts[key_idx]} {parts[key_idx + 1]}")
        else:
            candidate_keys = fetch_github_keys(principal)
            signers_path = tmp / "allowed_signers"
            lines = [f'{principal} namespaces="{SIGNING_NAMESPACE}" {k}' for k in candidate_keys]
            signers_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        receipt_bytes = receipt_path.read_bytes()
        verify_res = subprocess.run(
            [
                "ssh-keygen",
                "-Y",
                "verify",
                "-f",
                str(signers_path),
                "-I",
                principal,
                "-n",
                SIGNING_NAMESPACE,
                "-s",
                str(sig_path),
            ],
            input=receipt_bytes,
            capture_output=True,
        )
        need(
            verify_res.returncode == 0,
            f"SSH signature verification failed for principal {principal!r}: {verify_res.stderr.decode('utf-8', 'replace').strip()}",
        )

        for key_str in candidate_keys:
            single = tmp / "single_signer"
            single.write_text(f'{principal} namespaces="{SIGNING_NAMESPACE}" {key_str}\n', encoding="utf-8")
            r = subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-f",
                    str(single),
                    "-I",
                    principal,
                    "-n",
                    SIGNING_NAMESPACE,
                    "-s",
                    str(sig_path),
                ],
                input=receipt_bytes,
                capture_output=True,
            )
            if r.returncode == 0:
                return ssh_key_fingerprint(key_str)

        return "verified-unknown-fp"


def verify_github_challenge_online(challenge: dict[str, Any], repo_slug: str) -> None:
    """Optionally confirm that a github-issue-comment challenge exists and matches nonce."""
    if challenge["source"] != "github-issue-comment":
        return
    comment_id = challenge.get("comment_id")
    need(isinstance(comment_id, int) and comment_id > 0, "github-issue-comment challenge requires integer comment_id")
    url = f"https://api.github.com/repos/{repo_slug}/issues/comments/{comment_id}"
    headers = {
        "User-Agent": "cuda-emulator-hw-evidence-verifier",
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            comment = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise EvidenceError(f"failed to fetch GitHub challenge comment {comment_id}: {exc}") from exc

    author = (comment.get("user") or {}).get("login")
    need(author == challenge["issued_by"], f"challenge comment author {author!r} != issued_by {challenge['issued_by']!r}")
    body = comment.get("body") or ""
    need(challenge["nonce"] in body, "challenge nonce not found in referenced GitHub comment")
    need(challenge["seed_hex"] in body, "challenge seed_hex not found in referenced GitHub comment")


def recompute_via_emulator_bin(emu_bin: Path, seed_hex: str, batch_count: int) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="hw-verify-emu-") as td:
        tmp = Path(td)
        subprocess.run(
            [str(emu_bin), "--seed", seed_hex, "--batches", str(batch_count), "--out-dir", str(tmp)],
            check=True,
        )
        rows = []
        for idx in range(batch_count):
            raw = (tmp / f"batch_{idx:04d}.bin").read_bytes()
            rows.append(
                {
                    "batch_index": idx,
                    "output_bytes": len(raw),
                    "output_sha256": sha256_bytes(raw),
                }
            )
        return rows


def verify_bundle(
    bundle_dir: Path,
    *,
    repo_root: Path,
    allowed_signers: Path | None = None,
    allow_self_test: bool = False,
    require_real_gpu: bool = False,
    verify_github_challenge: bool = False,
    repo_slug: str = "0x666c6f/cuda-emulator",
    emulator_bin: Path | None = None,
) -> dict[str, Any]:
    """Verify a single hardware evidence bundle and return its structured verdict."""
    bundle_dir = bundle_dir.resolve()
    need(bundle_dir.is_dir(), f"bundle path is not a directory: {bundle_dir}")

    receipt_path = check_safe_relpath("receipt.json", bundle_dir, "receipt.json")
    receipt = check_exact_keys(
        load_json_strict(receipt_path, "receipt.json"),
        required={
            "schema",
            "mode",
            "is_real_gpu",
            "contributor",
            "kernel_id",
            "target_arch",
            "submitted_at",
            "manifest_sha256",
            "challenge_sha256",
            "batches_sha256",
        },
        optional=set(),
        label="receipt.json",
    )
    check_schema_version(receipt["schema"], "receipt.json")
    mode = receipt["mode"]
    need(mode in ("gpu", "self-test"), f"receipt.mode must be 'gpu' or 'self-test', got {mode!r}")
    need(receipt["is_real_gpu"] is (mode == "gpu"), "receipt.is_real_gpu disagrees with receipt.mode")
    if mode == "self-test":
        need(not require_real_gpu, "self-test bundle rejected because --require-real-gpu is set")
        need(allow_self_test, "self-test bundle rejected (pass --allow-self-test only for example/test bundles)")

    contributor = receipt["contributor"]
    need(LOGIN_RE.fullmatch(contributor) is not None, f"invalid contributor login: {contributor!r}")
    submitted_at = parse_iso8601(receipt["submitted_at"], "receipt.submitted_at")

    for hfield in ("manifest_sha256", "challenge_sha256", "batches_sha256"):
        need(
            isinstance(receipt[hfield], str) and SHA256_RE.fullmatch(receipt[hfield]) is not None,
            f"receipt.{hfield} is not a valid SHA-256 hex digest",
        )

    sig_path = check_safe_relpath("receipt.json.sig", bundle_dir, "receipt.json.sig")
    key_fingerprint = verify_ssh_signature(receipt_path, sig_path, contributor, allowed_signers)

    manifest_path = check_safe_relpath("manifest.json", bundle_dir, "manifest.json")
    challenge_path = check_safe_relpath("challenge.json", bundle_dir, "challenge.json")
    batches_path = check_safe_relpath("batches.json", bundle_dir, "batches.json")

    need(sha256_file(manifest_path) == receipt["manifest_sha256"], "manifest.json SHA-256 does not match signed receipt")
    need(sha256_file(challenge_path) == receipt["challenge_sha256"], "challenge.json SHA-256 does not match signed receipt")
    need(sha256_file(batches_path) == receipt["batches_sha256"], "batches.json SHA-256 does not match signed receipt")

    manifest = check_exact_keys(
        load_json_strict(manifest_path, "manifest.json"),
        required={
            "schema",
            "mode",
            "is_real_gpu",
            "kernel_id",
            "symbol",
            "source",
            "emulator_commit",
            "cuda_toolkit_version",
            "target_arch",
            "build_flags",
            "launch",
            "hardware",
            "artifacts",
        },
        optional={"optional_artifacts"},
        label="manifest.json",
    )
    check_schema_version(manifest["schema"], "manifest.json")
    need(manifest["mode"] == mode, "manifest.mode disagrees with receipt.mode")
    need(manifest["is_real_gpu"] is (mode == "gpu"), "manifest.is_real_gpu disagrees with mode")
    need(manifest["kernel_id"] == receipt["kernel_id"], "manifest.kernel_id disagrees with receipt.kernel_id")
    need(manifest["target_arch"] == receipt["target_arch"], "manifest.target_arch disagrees with receipt.target_arch")
    need(
        isinstance(manifest["emulator_commit"], str) and GIT_SHA_RE.fullmatch(manifest["emulator_commit"]) is not None,
        "manifest.emulator_commit must be a 40-char lowercase hex git SHA",
    )
    need(
        isinstance(manifest["cuda_toolkit_version"], str) and manifest["cuda_toolkit_version"].strip() != "",
        "manifest.cuda_toolkit_version must be non-empty",
    )
    need(isinstance(manifest["build_flags"], list) and len(manifest["build_flags"]) > 0, "manifest.build_flags must be a non-empty list")

    kernel_id = manifest["kernel_id"]
    need(kernel_id in KERNELS, f"unregistered kernel_id: {kernel_id!r}")
    spec = KERNELS[kernel_id]
    need(manifest["symbol"] == spec["symbol"], f"manifest.symbol {manifest['symbol']!r} != expected {spec['symbol']!r}")

    src_obj = check_exact_keys(manifest["source"], {"path", "sha256"}, set(), "manifest.source")
    need(src_obj["path"] == spec["source_path"], f"manifest.source.path {src_obj['path']!r} != expected {spec['source_path']!r}")
    need(SHA256_RE.fullmatch(src_obj["sha256"]) is not None, "manifest.source.sha256 is not valid SHA-256")
    repo_source = (repo_root / spec["source_path"]).resolve()
    need(repo_source.is_file(), f"repo kernel source not found: {repo_source}")
    actual_source_sha = sha256_file(repo_source)
    need(
        src_obj["sha256"] == actual_source_sha,
        f"kernel source SHA-256 mismatch: manifest has {src_obj['sha256']}, repo has {actual_source_sha}",
    )

    launch = check_exact_keys(manifest["launch"], {"grid", "block", "shared_bytes"}, set(), "manifest.launch")
    need(launch["grid"] == spec["grid"], f"manifest.launch.grid {launch['grid']} != expected {spec['grid']}")
    need(launch["block"] == spec["block"], f"manifest.launch.block {launch['block']} != expected {spec['block']}")
    need(launch["shared_bytes"] == spec["shared_bytes"], f"manifest.launch.shared_bytes != expected {spec['shared_bytes']}")

    hw = check_exact_keys(
        manifest["hardware"],
        {"product_name", "gpu_uuid", "vbios_version", "driver_version"},
        set(),
        "manifest.hardware",
    )

    artifacts = check_exact_keys(
        manifest["artifacts"],
        {"ptx", "cubin", "sass", "nvidia_smi", "device_props", "batches", "challenge"},
        set(),
        "manifest.artifacts",
    )
    resolved_artifacts: dict[str, Path] = {}
    for name, entry in artifacts.items():
        e = check_exact_keys(entry, {"path", "sha256"}, set(), f"manifest.artifacts.{name}")
        need(SHA256_RE.fullmatch(e["sha256"]) is not None, f"manifest.artifacts.{name}.sha256 is invalid")
        p = check_safe_relpath(e["path"], bundle_dir, f"manifest.artifacts.{name}.path")
        actual = sha256_file(p)
        need(actual == e["sha256"], f"artifact {name} ({e['path']}) SHA-256 mismatch: expected {e['sha256']}, got {actual}")
        resolved_artifacts[name] = p

    optional_present: list[str] = []
    if "optional_artifacts" in manifest:
        opt = check_exact_keys(
            manifest["optional_artifacts"],
            set(),
            {"ncu_report", "cc_attestation"},
            "manifest.optional_artifacts",
        )
        for name, entry in opt.items():
            e = check_exact_keys(entry, {"path", "sha256"}, set(), f"manifest.optional_artifacts.{name}")
            need(SHA256_RE.fullmatch(e["sha256"]) is not None, f"optional artifact {name} sha256 invalid")
            p = check_safe_relpath(e["path"], bundle_dir, f"manifest.optional_artifacts.{name}.path")
            actual = sha256_file(p)
            need(actual == e["sha256"], f"optional artifact {name} SHA-256 mismatch")
            optional_present.append(name)

    challenge = check_exact_keys(
        load_json_strict(challenge_path, "challenge.json"),
        required={
            "schema",
            "challenge_id",
            "source",
            "issued_by",
            "issued_at",
            "expires_at",
            "kernel_id",
            "target_arch",
            "nonce",
            "seed_hex",
        },
        optional={"issue_number", "comment_id", "comment_url", "base_commit"},
        label="challenge.json",
    )
    check_schema_version(challenge["schema"], "challenge.json")
    need(challenge["kernel_id"] == kernel_id, "challenge.kernel_id disagrees with manifest.kernel_id")
    need(challenge["target_arch"] == manifest["target_arch"], "challenge.target_arch disagrees with manifest.target_arch")
    if mode == "gpu":
        need(
            challenge["source"] in ("github-issue-comment", "main-commit"),
            f"gpu mode requires source in ('github-issue-comment', 'main-commit'), got {challenge['source']!r}",
        )
    need(SEED_HEX_RE.fullmatch(challenge["seed_hex"]) is not None, "challenge.seed_hex must be 16 lowercase hex chars")
    expected_seed = derive_challenge_seed(
        challenge["challenge_id"],
        challenge["kernel_id"],
        challenge["target_arch"],
        challenge["nonce"],
    )
    need(
        challenge["seed_hex"] == expected_seed,
        f"challenge.seed_hex mismatch: got {challenge['seed_hex']}, expected {expected_seed}",
    )
    issued_at = parse_iso8601(challenge["issued_at"], "challenge.issued_at")
    expires_at = parse_iso8601(challenge["expires_at"], "challenge.expires_at")
    need(expires_at > issued_at, "challenge.expires_at must be after challenge.issued_at")
    need(submitted_at >= issued_at, "receipt.submitted_at is before challenge.issued_at")
    need(submitted_at <= expires_at, "receipt.submitted_at is after challenge.expires_at (challenge expired)")

    if verify_github_challenge and mode == "gpu":
        verify_github_challenge_online(challenge, repo_slug)

    batches_doc = check_exact_keys(
        load_json_strict(batches_path, "batches.json"),
        required={
            "schema",
            "kernel_id",
            "seed_hex",
            "prng",
            "batch_count",
            "input_dtype",
            "input_count",
            "output_dtype",
            "output_count",
            "batches",
        },
        optional=set(),
        label="batches.json",
    )
    check_schema_version(batches_doc["schema"], "batches.json")
    need(batches_doc["kernel_id"] == kernel_id, "batches.kernel_id mismatch")
    need(batches_doc["seed_hex"] == challenge["seed_hex"], "batches.seed_hex disagrees with challenge.seed_hex")
    need(batches_doc["prng"] == "splitmix64", "batches.prng must be 'splitmix64'")
    batch_rows = batches_doc["batches"]
    need(isinstance(batch_rows, list) and len(batch_rows) == batches_doc["batch_count"] and len(batch_rows) >= 1,
         "batches.batches length disagrees with batch_count")

    expected_batches = compute_expected_batches(kernel_id, challenge["seed_hex"], len(batch_rows))
    if emulator_bin is not None:
        emu_batches = recompute_via_emulator_bin(emulator_bin, challenge["seed_hex"], len(batch_rows))
        need(emu_batches == expected_batches, "compiled emu_runner disagreed with reference evaluator")

    for i, (got, exp) in enumerate(zip(batch_rows, expected_batches)):
        row = check_exact_keys(got, {"batch_index", "output_bytes", "output_sha256", "elapsed_ms"}, set(), f"batches[{i}]")
        need(row["batch_index"] == i, f"batches[{i}].batch_index != {i}")
        need(row["output_bytes"] == exp["output_bytes"], f"batches[{i}].output_bytes mismatch")
        need(
            row["output_sha256"] == exp["output_sha256"],
            f"batch {i} output SHA-256 mismatch: bundle has {row['output_sha256']}, emulator computed {exp['output_sha256']}",
        )

    target_major, target_minor, _ = parse_target_arch(manifest["target_arch"])
    device_props = check_exact_keys(
        load_json_strict(resolved_artifacts["device_props"], "device_props.json"),
        required={
            "device_index",
            "name",
            "uuid",
            "major",
            "minor",
            "multi_processor_count",
            "total_global_mem",
            "shared_mem_per_block",
            "warp_size",
            "pci_bus_id",
            "pci_device_id",
            "cuda_driver_version",
            "cuda_runtime_version",
        },
        optional=set(),
        label="device_props.json",
    )
    need(
        device_props["major"] == target_major and device_props["minor"] == target_minor,
        f"device_props compute capability sm_{device_props['major']}{device_props['minor']} "
        f"does not match target_arch {manifest['target_arch']}",
    )
    need(device_props["uuid"] == hw["gpu_uuid"], "device_props.uuid disagrees with manifest.hardware.gpu_uuid")
    need(device_props["name"] == hw["product_name"], "device_props.name disagrees with manifest.hardware.product_name")

    smi_text = resolved_artifacts["nvidia_smi"].read_text(encoding="utf-8", errors="replace")
    sass_text = resolved_artifacts["sass"].read_text(encoding="utf-8", errors="replace")
    check_sass_consistency(sass_text, manifest["target_arch"], manifest["symbol"])

    if mode == "gpu":
        for label, text in (("nvidia_smi_q.txt", smi_text), ("cuobjdump_sass.txt", sass_text)):
            need(SELF_TEST_SENTINEL not in text, f"{label} contains self-test sentinel in gpu mode")
        need(SELF_TEST_SENTINEL not in hw["product_name"], "manifest.hardware.product_name contains self-test sentinel in gpu mode")
        need(
            GPU_UUID_RE.fullmatch(hw["gpu_uuid"]) is not None and hw["gpu_uuid"] != "GPU-00000000-0000-0000-0000-000000000000",
            f"invalid or placeholder GPU UUID in gpu mode: {hw['gpu_uuid']!r}",
        )
        smi_fields = parse_nvidia_smi_q(smi_text)
        for field in ("product_name", "gpu_uuid", "vbios_version", "driver_version"):
            need(field in smi_fields, f"nvidia_smi_q.txt is missing field {field!r}")
            need(
                smi_fields[field] == hw[field],
                f"nvidia_smi_q.txt {field} ({smi_fields[field]!r}) != manifest.hardware.{field} ({hw[field]!r})",
            )
        need(device_props["multi_processor_count"] > 0, "device_props.multi_processor_count must be > 0 in gpu mode")
        need(device_props["total_global_mem"] > 0, "device_props.total_global_mem must be > 0 in gpu mode")

    return {
        "bundle": str(bundle_dir),
        "status": "PASS",
        "mode": mode,
        "is_real_gpu": mode == "gpu",
        "kernel_id": kernel_id,
        "target_arch": manifest["target_arch"],
        "contributor": contributor,
        "key_fingerprint": key_fingerprint,
        "gpu_uuid": hw["gpu_uuid"],
        "product_name": hw["product_name"],
        "driver_version": hw["driver_version"],
        "cuda_toolkit_version": manifest["cuda_toolkit_version"],
        "batches_verified": len(batch_rows),
        "optional_artifacts": optional_present,
        "cc_attestation_present": "cc_attestation" in optional_present,
    }


def compute_trust_levels(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-(kernel_id, target_arch) trust levels from verified bundles."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r["status"] != "PASS":
            continue
        key = f"{r['kernel_id']}@{r['target_arch']}"
        grouped[key].append(r)

    summary: dict[str, dict[str, Any]] = {}
    for key, items in sorted(grouped.items()):
        gpu_items = [x for x in items if x["is_real_gpu"]]
        if not gpu_items:
            summary[key] = {
                "trust_level": "self-test",
                "real_gpu_bundles": 0,
                "distinct_contributors": 0,
                "distinct_keys": 0,
                "distinct_gpu_uuids": 0,
                "maintainer_reproduced": False,
                "cc_attested_bundles": 0,
            }
            continue

        contributors = {x["contributor"] for x in gpu_items}
        key_fps = {x["key_fingerprint"] for x in gpu_items}
        uuids = {x["gpu_uuid"] for x in gpu_items}
        maintainer_repro = any(x["contributor"] == MAINTAINER_LOGIN for x in gpu_items)
        independent_count = min(len(contributors), len(key_fps), len(uuids))
        cc_count = sum(1 for x in gpu_items if x["cc_attestation_present"])

        if maintainer_repro and independent_count >= 2:
            level = "maintainer-reproduced+cross-validated"
        elif maintainer_repro:
            level = "maintainer-reproduced"
        elif independent_count >= 2:
            level = "cross-validated"
        else:
            level = "single-attested"

        summary[key] = {
            "trust_level": level,
            "real_gpu_bundles": len(gpu_items),
            "distinct_contributors": len(contributors),
            "distinct_keys": len(key_fps),
            "distinct_gpu_uuids": len(uuids),
            "maintainer_reproduced": maintainer_repro,
            "cc_attested_bundles": cc_count,
        }
    return summary


def format_markdown(results: list[dict[str, Any]], trust: dict[str, dict[str, Any]]) -> str:
    bt = chr(96)
    lines = ["## Hardware Evidence Verification Report", ""]
    if not results:
        lines.append("No hardware evidence bundles found.")
        return "\n".join(lines) + "\n"

    lines.append("| Bundle | Status | Mode | Kernel | Arch | Contributor | GPU | Batches |")
    lines.append("|---|---|---|---|---|---|---|---:|")
    for r in results:
        name = Path(r["bundle"]).name
        if r["status"] == "PASS":
            lines.append(
                f"| {bt}{name}{bt} | PASS | {bt}{r['mode']}{bt} | {bt}{r['kernel_id']}{bt} | "
                f"{bt}{r['target_arch']}{bt} | {bt}{r['contributor']}{bt} | {r['product_name']} | {r['batches_verified']} |"
            )
        else:
            lines.append(f"| {bt}{name}{bt} | FAIL | - | - | - | - | {r['error']} | - |")

    if trust:
        lines.extend(["", "### Trust Levels", ""])
        lines.append("| Target | Trust Level | Real GPU Bundles | Independent (Contrib/Key/UUID) | Maintainer Repro |")
        lines.append("|---|---|---:|---:|---|")
        for target, info in sorted(trust.items()):
            indep = min(info["distinct_contributors"], info["distinct_keys"], info["distinct_gpu_uuids"])
            repro = "yes" if info["maintainer_reproduced"] else "no"
            lines.append(
                f"| {bt}{target}{bt} | {bt}{info['trust_level']}{bt} | {info['real_gpu_bundles']} | "
                f"{indep} ({info['distinct_contributors']}/{info['distinct_keys']}/{info['distinct_gpu_uuids']}) | {repro} |"
            )
    return "\n".join(lines) + "\n"


def discover_bundles(scan_root: Path, include_examples: bool) -> list[Path]:
    bundles: list[Path] = []
    if not scan_root.exists():
        return bundles
    for receipt in sorted(scan_root.rglob("receipt.json")):
        bdir = receipt.parent
        if not include_examples and "examples" in bdir.relative_to(scan_root).parts:
            continue
        bundles.append(bdir)
    return bundles


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify cuda-emulator hardware validation evidence bundles")
    p.add_argument("bundles", nargs="*", help="Bundle directories to verify")
    p.add_argument("--scan", help="Scan a directory tree for bundles containing receipt.json")
    p.add_argument("--include-examples", action="store_true", help="Include examples/ when using --scan")
    p.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    p.add_argument("--allowed-signers", help="Local ssh-keygen allowed_signers file (offline/test mode)")
    p.add_argument("--allow-self-test", action="store_true", help="Allow mode=self-test bundles")
    p.add_argument("--require-real-gpu", action="store_true", help="Reject any self-test bundle")
    p.add_argument("--verify-github-challenge", action="store_true", help="Verify challenge comment via GitHub API")
    p.add_argument("--repo-slug", default="0x666c6f/cuda-emulator")
    p.add_argument("--emulator-bin", help="Optional compiled emu_runner binary")
    p.add_argument("--json-out", help="Write structured JSON report to path")
    p.add_argument("--markdown-out", help="Write Markdown report to path")
    args = p.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    allowed_signers = Path(args.allowed_signers).resolve() if args.allowed_signers else None
    emu_bin = Path(args.emulator_bin).resolve() if args.emulator_bin else None

    bundle_dirs: list[Path] = [Path(b).resolve() for b in args.bundles]
    if args.scan:
        bundle_dirs.extend(discover_bundles(Path(args.scan).resolve(), args.include_examples))

    results: list[dict[str, Any]] = []
    failed = False
    for bdir in bundle_dirs:
        try:
            verdict = verify_bundle(
                bdir,
                repo_root=repo_root,
                allowed_signers=allowed_signers,
                allow_self_test=args.allow_self_test,
                require_real_gpu=args.require_real_gpu,
                verify_github_challenge=args.verify_github_challenge,
                repo_slug=args.repo_slug,
                emulator_bin=emu_bin,
            )
            results.append(verdict)
        except EvidenceError as exc:
            failed = True
            results.append({"bundle": str(bdir), "status": "FAIL", "error": str(exc)})

    trust = compute_trust_levels(results)
    report = {"ok": not failed, "results": results, "trust": trust}
    md = format_markdown(results, trust)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
