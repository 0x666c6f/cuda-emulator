#!/usr/bin/env python3
"""Zero-trust CI verifier for cuda-emulator hardware validation evidence bundles."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_DEFAULT))

from tools.hw_evidence import MAINTAINER_LOGIN, SIGNING_NAMESPACE, TRUSTED_MAINTAINERS
from tools.hw_evidence.common import (
    ARCH_FAMILY_NAMES,
    BUNDLE_NAME_RE,
    CHALLENGE_ID_RE,
    GIT_SHA_RE,
    GPU_UUID_RE,
    KERNELS,
    LOGIN_RE,
    MAX_BATCHES,
    MAX_CHALLENGE_LIFETIME_DAYS,
    MAX_CUBIN_BYTES,
    MAX_TEXT_BYTES,
    NONCE_HEX_RE,
    SAFE_BUILD_FLAG_RE,
    SEED_HEX_RE,
    SELF_TEST_SENTINEL,
    SHA256_RE,
    TOOLKIT_VER_RE,
    EvidenceError,
    check_cubin_elf,
    check_exact_int,
    check_exact_int_list,
    check_exact_keys,
    check_exact_number,
    check_ptx_consistency,
    check_safe_relpath,
    check_sass_consistency,
    check_schema_version,
    compute_expected_batches,
    derive_challenge_seed,
    load_json_strict,
    md_escape,
    need,
    parse_iso8601,
    parse_json_strict_text,
    parse_nvidia_smi_q,
    parse_target_arch,
    read_bytes_bounded,
    sha256_bytes,
    sha256_file,
)

FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(\{.*?\})\s*\n```", re.S)
EVIDENCE_HINT_FILES = frozenset({"receipt.json", "manifest.json", "challenge.json", "batches.json"})
ALLOWED_KEY_PREFIXES = ("ssh-ed25519", "sk-ssh-ed25519@openssh.com", "ecdsa-sha2-nistp256", "sk-ecdsa-sha2-nistp256@openssh.com")


class _SafeApiRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header if a redirect leaves api.github.com."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            host = urllib.parse.urlparse(newurl).hostname or ""
            if host.lower() != "api.github.com":
                new_req.remove_header("Authorization")
                new_req.remove_header("authorization")
        return new_req


_API_OPENER = urllib.request.build_opener(_SafeApiRedirectHandler)


def github_api_get_json(url: str) -> Any:
    parsed = urllib.parse.urlparse(url)
    need(parsed.scheme == "https" and (parsed.hostname or "").lower() == "api.github.com",
         f"refusing non-api.github.com API URL: {url}")
    headers = {
        "User-Agent": "cuda-emulator-hw-evidence-verifier",
        "Accept": "application/vnd.github+json",
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _API_OPENER.open(req, timeout=15) as resp:
            body = resp.read(2 * 1024 * 1024).decode("utf-8")
            return json.loads(body)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"GitHub API request failed for {url}: {exc}") from exc


def fetch_github_account_and_signing_keys(login: str) -> tuple[int, list[str]]:
    """Fetch immutable GitHub numeric user ID and SSH signing keys ONLY (never auth .keys)."""
    need(LOGIN_RE.fullmatch(login) is not None, f"invalid GitHub login: {login!r}")
    user_obj = github_api_get_json(f"https://api.github.com/users/{login}")
    need(isinstance(user_obj, dict) and type(user_obj.get("id")) is int,
         f"could not resolve numeric GitHub user id for {login!r}")
    user_id = user_obj["id"]

    data = github_api_get_json(f"https://api.github.com/users/{login}/ssh_signing_keys")
    need(isinstance(data, list), f"unexpected ssh_signing_keys response for {login!r}")
    keys: list[str] = []
    for item in data:
        k = item.get("key") if isinstance(item, dict) else None
        if isinstance(k, str):
            k = k.strip()
            if k.startswith(ALLOWED_KEY_PREFIXES):
                keys.append(k)
    deduped = list(dict.fromkeys(keys))
    need(bool(deduped),
         f"no allowed SSH signing keys (ed25519/ecdsa) found on GitHub ssh_signing_keys for {login!r}")
    return user_id, deduped


def ssh_key_fingerprint(pubkey_line: str) -> str:
    res = subprocess.run(
        ["ssh-keygen", "-lf", "-"],
        input=pubkey_line.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    parts = res.stdout.decode("utf-8").strip().split()
    need(len(parts) >= 2 and parts[1].startswith("SHA256:"),
         f"unexpected ssh-keygen -lf output: {res.stdout!r}")
    return parts[1]


def verify_ssh_signature(
    receipt_path: Path,
    sig_path: Path,
    principal: str,
    allowed_signers_file: Path | None,
) -> tuple[str, str]:
    """Verify receipt.json.sig. Returns (account_key, verified_key_fingerprint)."""
    need(sig_path.is_file(), f"missing signature file: {sig_path.name}")
    need(not sig_path.is_symlink(), f"signature file must not be a symlink: {sig_path.name}")
    need(LOGIN_RE.fullmatch(principal) is not None, f"invalid signer principal: {principal!r}")
    norm_principal = principal.lower()

    with tempfile.TemporaryDirectory(prefix="hw-sig-") as td:
        tmp = Path(td)
        if allowed_signers_file is not None:
            account_key = f"login:{norm_principal}"
            candidate_keys: list[str] = []
            for line in allowed_signers_file.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if parts[0].lower() == norm_principal and len(parts) >= 3:
                    key_idx = 1
                    while key_idx < len(parts) and not parts[key_idx].startswith(("ssh-", "ecdsa-", "sk-")):
                        key_idx += 1
                    if key_idx + 1 < len(parts):
                        cand = f"{parts[key_idx]} {parts[key_idx + 1]}"
                        if cand.startswith(ALLOWED_KEY_PREFIXES):
                            candidate_keys.append(cand)
            need(bool(candidate_keys), f"no allowed signing keys for {norm_principal!r} in {allowed_signers_file}")
        else:
            user_id, candidate_keys = fetch_github_account_and_signing_keys(norm_principal)
            account_key = f"ghid:{user_id}"

        receipt_bytes = read_bytes_bounded(receipt_path, 65536, "receipt.json")
        for key_str in candidate_keys:
            single = tmp / "single_signer"
            single.write_text(f'{norm_principal} namespaces="{SIGNING_NAMESPACE}" {key_str}\n', encoding="utf-8")
            r = subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-f",
                    str(single),
                    "-I",
                    norm_principal,
                    "-n",
                    SIGNING_NAMESPACE,
                    "-s",
                    str(sig_path),
                ],
                input=receipt_bytes,
                capture_output=True,
            )
            if r.returncode == 0:
                return account_key, ssh_key_fingerprint(key_str)

        raise EvidenceError(f"SSH signature verification failed for principal {norm_principal!r}")


def extract_json_blocks_from_comment(body: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for m in FENCED_JSON_RE.finditer(body):
        try:
            obj = parse_json_strict_text(m.group(1), "comment JSON block")
            if isinstance(obj, dict):
                blocks.append(obj)
        except EvidenceError:
            continue
    if not blocks:
        stripped = body.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = parse_json_strict_text(stripped, "comment body JSON")
                if isinstance(obj, dict):
                    blocks.append(obj)
            except EvidenceError:
                pass
    return blocks


def verify_github_challenge_online(
    challenge: dict[str, Any],
    comment_id: int,
    repo_slug: str,
) -> None:
    """Verify challenge against the exact maintainer-authored GitHub issue comment."""
    comment = github_api_get_json(f"https://api.github.com/repos/{repo_slug}/issues/comments/{comment_id}")
    need(isinstance(comment, dict), f"unexpected GitHub comment response for {comment_id}")

    author = ((comment.get("user") or {}).get("login") or "").lower()
    need(author in TRUSTED_MAINTAINERS,
         f"challenge comment author {author!r} is not in TRUSTED_MAINTAINERS {sorted(TRUSTED_MAINTAINERS)}")
    need(author == challenge["issued_by"].lower(),
         f"challenge comment author {author!r} != challenge.issued_by {challenge['issued_by']!r}")

    if "issue_number" in challenge:
        issue_url = str(comment.get("issue_url") or "")
        need(issue_url.endswith(f"/issues/{challenge['issue_number']}"),
             f"comment {comment_id} does not belong to issue #{challenge['issue_number']}")

    created_at = parse_iso8601(comment.get("created_at"), "comment.created_at")
    issued_at = parse_iso8601(challenge["issued_at"], "challenge.issued_at")
    delta = abs((created_at - issued_at).total_seconds())
    need(delta <= 3600,
         f"challenge.issued_at differs from GitHub comment created_at by {int(delta)}s (max 3600s)")

    body = comment.get("body") or ""
    blocks = extract_json_blocks_from_comment(body)
    need(any(b == challenge for b in blocks),
         "GitHub comment body does not contain an exact structured JSON block matching challenge.json")


def recompute_via_emulator_bin(emu_bin: Path, seed_hex: str, batch_count: int) -> list[dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="hw-verify-emu-") as td:
        tmp = Path(td)
        res = subprocess.run(
            [str(emu_bin), "--seed", seed_hex, "--batches", str(batch_count), "--out-dir", str(tmp)],
            capture_output=True,
            text=True,
        )
        need(res.returncode == 0, f"emu_runner failed (exit {res.returncode}): {res.stderr.strip()}")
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


def load_canonical_cubins(repo_root: Path) -> dict[str, str]:
    p = repo_root / "evidence" / "hardware" / "canonical_cubins.json"
    if not p.is_file():
        return {}
    data = load_json_strict(p, "canonical_cubins.json")
    need(isinstance(data, dict), "canonical_cubins.json must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}


def verify_bundle(
    bundle_dir: Path,
    *,
    repo_root: Path,
    allowed_signers: Path | None = None,
    allow_self_test: bool = False,
    require_real_gpu: bool = False,
    verify_github_challenge: bool = True,
    enforce_live_expiry: bool = False,
    repo_slug: str = "0x666c6f/cuda-emulator",
    emulator_bin: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Verify a single hardware evidence bundle. Returns AGREES, DISAGREES, or raises EvidenceError."""
    bundle_dir = bundle_dir.resolve()
    need(bundle_dir.is_dir(), f"bundle path is not a directory: {bundle_dir}")
    need(BUNDLE_NAME_RE.fullmatch(bundle_dir.name) is not None,
         f"bundle directory name contains disallowed characters: {bundle_dir.name!r}")
    now = now_utc or datetime.now(timezone.utc)

    # 1. Strict receipt.json schema check.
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
            "challenge_comment_id",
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

    contributor_raw = receipt["contributor"]
    need(isinstance(contributor_raw, str) and LOGIN_RE.fullmatch(contributor_raw) is not None,
         f"invalid contributor login: {contributor_raw!r}")
    contributor = contributor_raw.lower()
    submitted_at = parse_iso8601(receipt["submitted_at"], "receipt.submitted_at")
    need(submitted_at <= now + timedelta(seconds=300),
         f"receipt.submitted_at ({receipt['submitted_at']}) is in the future")

    comment_id = receipt["challenge_comment_id"]
    if mode == "gpu":
        check_exact_int(comment_id, "receipt.challenge_comment_id", min_val=1)
    else:
        need(comment_id is None or (type(comment_id) is int and comment_id >= 1),
             "receipt.challenge_comment_id must be null or positive integer")

    for hfield in ("manifest_sha256", "challenge_sha256", "batches_sha256"):
        need(isinstance(receipt[hfield], str) and SHA256_RE.fullmatch(receipt[hfield]) is not None,
             f"receipt.{hfield} is not a valid SHA-256 hex digest")

    # 2. Verify SSH signature BEFORE trusting contents.
    sig_path = check_safe_relpath("receipt.json.sig", bundle_dir, "receipt.json.sig")
    account_key, key_fingerprint = verify_ssh_signature(receipt_path, sig_path, contributor, allowed_signers)

    # 3. Verify hashes of manifest.json, challenge.json, batches.json against signed receipt.
    manifest_path = check_safe_relpath("manifest.json", bundle_dir, "manifest.json")
    challenge_path = check_safe_relpath("challenge.json", bundle_dir, "challenge.json")
    batches_path = check_safe_relpath("batches.json", bundle_dir, "batches.json")

    need(sha256_file(manifest_path) == receipt["manifest_sha256"], "manifest.json SHA-256 does not match signed receipt")
    need(sha256_file(challenge_path) == receipt["challenge_sha256"], "challenge.json SHA-256 does not match signed receipt")
    need(sha256_file(batches_path) == receipt["batches_sha256"], "batches.json SHA-256 does not match signed receipt")

    # 4. Schema-check manifest.json and verify all artifacts.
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
    need(isinstance(manifest["emulator_commit"], str) and GIT_SHA_RE.fullmatch(manifest["emulator_commit"]) is not None,
         "manifest.emulator_commit must be a 40-char lowercase hex git SHA")
    need(isinstance(manifest["cuda_toolkit_version"], str) and manifest["cuda_toolkit_version"].strip() != "",
         "manifest.cuda_toolkit_version must be non-empty")
    need(isinstance(manifest["build_flags"], list) and len(manifest["build_flags"]) > 0,
         "manifest.build_flags must be a non-empty list")
    for bf in manifest["build_flags"]:
        need(isinstance(bf, str), "manifest.build_flags entries must be strings")
        if mode == "gpu":
            need(SAFE_BUILD_FLAG_RE.fullmatch(bf) is not None, f"disallowed build flag in gpu mode: {bf!r}")
    if mode == "gpu":
        need(TOOLKIT_VER_RE.fullmatch(manifest["cuda_toolkit_version"]) is not None,
             f"invalid cuda_toolkit_version in gpu mode: {manifest['cuda_toolkit_version']!r}")

    target_major, target_minor, _ = parse_target_arch(manifest["target_arch"])
    kernel_id = manifest["kernel_id"]
    need(isinstance(kernel_id, str) and kernel_id in KERNELS, f"unregistered kernel_id: {kernel_id!r}")
    spec = KERNELS[kernel_id]
    need(manifest["symbol"] == spec["symbol"], f"manifest.symbol {manifest['symbol']!r} != expected {spec['symbol']!r}")

    src_obj = check_exact_keys(manifest["source"], {"path", "sha256"}, set(), "manifest.source")
    need(src_obj["path"] == spec["source_path"], f"manifest.source.path {src_obj['path']!r} != expected {spec['source_path']!r}")
    need(isinstance(src_obj["sha256"], str) and SHA256_RE.fullmatch(src_obj["sha256"]) is not None,
         "manifest.source.sha256 is not valid SHA-256")
    repo_source = (repo_root / spec["source_path"]).resolve()
    need(repo_source.is_file(), f"repo kernel source not found: {repo_source}")
    actual_source_sha = sha256_file(repo_source)
    need(src_obj["sha256"] == actual_source_sha,
         f"kernel source SHA-256 mismatch: manifest has {src_obj['sha256']}, repo has {actual_source_sha}")

    launch = check_exact_keys(manifest["launch"], {"grid", "block", "shared_bytes"}, set(), "manifest.launch")
    check_exact_int_list(launch["grid"], spec["grid"], "manifest.launch.grid")
    check_exact_int_list(launch["block"], spec["block"], "manifest.launch.block")
    need(type(launch["shared_bytes"]) is int and launch["shared_bytes"] == spec["shared_bytes"],
         f"manifest.launch.shared_bytes != expected {spec['shared_bytes']}")

    hw = check_exact_keys(
        manifest["hardware"],
        {"product_name", "gpu_uuid", "vbios_version", "driver_version"},
        set(),
        "manifest.hardware",
    )
    for hwk in ("product_name", "gpu_uuid", "vbios_version", "driver_version"):
        need(isinstance(hw[hwk], str) and hw[hwk].strip() != "", f"manifest.hardware.{hwk} must be non-empty string")

    artifacts = check_exact_keys(
        manifest["artifacts"],
        {"ptx", "cubin", "sass", "nvidia_smi", "device_props", "batches", "challenge"},
        set(),
        "manifest.artifacts",
    )
    resolved_artifacts: dict[str, Path] = {}
    seen_paths: set[Path] = set()
    expected_bundle_files: set[Path] = {receipt_path.resolve(), sig_path.resolve(), manifest_path.resolve()}
    for name, entry in artifacts.items():
        e = check_exact_keys(entry, {"path", "sha256"}, set(), f"manifest.artifacts.{name}")
        need(isinstance(e["sha256"], str) and SHA256_RE.fullmatch(e["sha256"]) is not None,
             f"manifest.artifacts.{name}.sha256 is invalid")
        p = check_safe_relpath(e["path"], bundle_dir, f"manifest.artifacts.{name}.path")
        rp = p.resolve()
        need(rp not in seen_paths, f"artifact {name} reuses path already bound to another artifact: {e['path']}")
        seen_paths.add(rp)
        expected_bundle_files.add(rp)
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
            need(isinstance(e["sha256"], str) and SHA256_RE.fullmatch(e["sha256"]) is not None,
                 f"optional artifact {name} sha256 invalid")
            p = check_safe_relpath(e["path"], bundle_dir, f"manifest.optional_artifacts.{name}.path")
            rp = p.resolve()
            need(rp not in seen_paths, f"optional artifact {name} reuses another artifact path")
            seen_paths.add(rp)
            expected_bundle_files.add(rp)
            actual = sha256_file(p)
            need(actual == e["sha256"], f"optional artifact {name} SHA-256 mismatch")
            if name == "cc_attestation":
                cc_obj = load_json_strict(p, "cc_attestation.json")
                need(isinstance(cc_obj, dict) and len(cc_obj) > 0, "cc_attestation.json must be a non-empty JSON object")
            optional_present.append(name)

    # Reject unsigned extra files inside the bundle directory.
    for child in bundle_dir.iterdir():
        need(not child.is_symlink(), f"unexpected symlink inside bundle: {child.name}")
        need(child.is_file(), f"unexpected subdirectory inside bundle: {child.name}")
        need(child.resolve() in expected_bundle_files, f"unexpected unsigned file inside bundle: {child.name}")

    # 5. Challenge-response verification.
    challenge = check_exact_keys(
        load_json_strict(challenge_path, "challenge.json"),
        required={
            "schema",
            "challenge_id",
            "source",
            "issued_by",
            "recipient",
            "issued_at",
            "expires_at",
            "kernel_id",
            "target_arch",
            "nonce",
            "seed_hex",
        },
        optional={"issue_number"},
        label="challenge.json",
    )
    check_schema_version(challenge["schema"], "challenge.json")
    need(isinstance(challenge["challenge_id"], str) and CHALLENGE_ID_RE.fullmatch(challenge["challenge_id"]) is not None,
         "challenge.challenge_id is invalid")
    need(isinstance(challenge["nonce"], str) and NONCE_HEX_RE.fullmatch(challenge["nonce"]) is not None,
         "challenge.nonce must be 32..128 lowercase hex chars")
    need(isinstance(challenge["issued_by"], str) and LOGIN_RE.fullmatch(challenge["issued_by"]) is not None,
         "challenge.issued_by is invalid")
    need(isinstance(challenge["recipient"], str) and LOGIN_RE.fullmatch(challenge["recipient"]) is not None,
         "challenge.recipient is invalid")
    need(challenge["recipient"].lower() == contributor,
         f"challenge.recipient ({challenge['recipient']!r}) != receipt.contributor ({contributor!r})")
    need(challenge["kernel_id"] == kernel_id, "challenge.kernel_id disagrees with manifest.kernel_id")
    need(challenge["target_arch"] == manifest["target_arch"], "challenge.target_arch disagrees with manifest.target_arch")
    if mode == "gpu":
        need(challenge["source"] == "github-issue-comment",
             f"gpu mode requires challenge.source == 'github-issue-comment', got {challenge['source']!r}")
        need(challenge["issued_by"].lower() in TRUSTED_MAINTAINERS,
             f"challenge.issued_by ({challenge['issued_by']!r}) is not a trusted maintainer")
    else:
        need(challenge["source"] in ("self-test", "github-issue-comment"),
             f"invalid challenge.source: {challenge['source']!r}")

    need(isinstance(challenge["seed_hex"], str) and SEED_HEX_RE.fullmatch(challenge["seed_hex"]) is not None,
         "challenge.seed_hex must be 16 lowercase hex chars")
    expected_seed = derive_challenge_seed(
        challenge_id=challenge["challenge_id"],
        kernel_id=challenge["kernel_id"],
        target_arch=challenge["target_arch"],
        recipient=challenge["recipient"],
        nonce=challenge["nonce"],
    )
    need(challenge["seed_hex"] == expected_seed,
         f"challenge.seed_hex mismatch: got {challenge['seed_hex']}, expected {expected_seed}")

    issued_at = parse_iso8601(challenge["issued_at"], "challenge.issued_at")
    expires_at = parse_iso8601(challenge["expires_at"], "challenge.expires_at")
    need(expires_at > issued_at, "challenge.expires_at must be after challenge.issued_at")
    if mode == "gpu":
        need((expires_at - issued_at) <= timedelta(days=MAX_CHALLENGE_LIFETIME_DAYS),
             f"challenge lifetime exceeds {MAX_CHALLENGE_LIFETIME_DAYS} days")
    need(submitted_at >= issued_at, "receipt.submitted_at is before challenge.issued_at")
    need(submitted_at <= expires_at, "receipt.submitted_at is after challenge.expires_at (challenge expired)")
    if enforce_live_expiry and mode == "gpu":
        need(now <= expires_at, "challenge has expired relative to current UTC time")

    if verify_github_challenge and mode == "gpu":
        verify_github_challenge_online(challenge, comment_id, repo_slug)

    # 6. Validate batches.json schema & strict types.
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
    need(batches_doc["input_dtype"] == spec["input_dtype"], "batches.input_dtype mismatch")
    need(type(batches_doc["input_count"]) is int and batches_doc["input_count"] == spec["input_count"],
         "batches.input_count mismatch")
    need(batches_doc["output_dtype"] == spec["output_dtype"], "batches.output_dtype mismatch")
    need(type(batches_doc["output_count"]) is int and batches_doc["output_count"] == spec["output_count"],
         "batches.output_count mismatch")

    min_batches = spec["default_batches"] if mode == "gpu" else 1
    batch_count = check_exact_int(batches_doc["batch_count"], "batches.batch_count", min_val=min_batches, max_val=MAX_BATCHES)
    batch_rows = batches_doc["batches"]
    need(isinstance(batch_rows, list) and len(batch_rows) == batch_count,
         "batches.batches length disagrees with batch_count")

    # 7. Hardware & binary artifact consistency checks BEFORE comparing outputs.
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
    for ik in ("device_index", "major", "minor", "multi_processor_count", "total_global_mem",
               "shared_mem_per_block", "warp_size", "pci_bus_id", "pci_device_id",
               "cuda_driver_version", "cuda_runtime_version"):
        check_exact_int(device_props[ik], f"device_props.{ik}", min_val=0)
    need(isinstance(device_props["name"], str) and isinstance(device_props["uuid"], str),
         "device_props.name and uuid must be strings")

    need(device_props["major"] == target_major and device_props["minor"] == target_minor,
         f"device_props compute capability sm_{device_props['major']}{device_props['minor']} "
         f"does not match target_arch {manifest['target_arch']}")
    need(device_props["uuid"].lower() == hw["gpu_uuid"].lower(),
         "device_props.uuid disagrees with manifest.hardware.gpu_uuid")
    need(device_props["name"] == hw["product_name"],
         "device_props.name disagrees with manifest.hardware.product_name")

    ptx_text = read_bytes_bounded(resolved_artifacts["ptx"], MAX_TEXT_BYTES, "kernel.ptx").decode("utf-8", errors="replace")
    cubin_bytes = read_bytes_bounded(resolved_artifacts["cubin"], MAX_CUBIN_BYTES, "kernel.cubin")
    smi_text = read_bytes_bounded(resolved_artifacts["nvidia_smi"], MAX_TEXT_BYTES, "nvidia_smi_q.txt").decode("utf-8", errors="replace")
    sass_text = read_bytes_bounded(resolved_artifacts["sass"], MAX_TEXT_BYTES, "cuobjdump_sass.txt").decode("utf-8", errors="replace")

    check_ptx_consistency(ptx_text, manifest["target_arch"], manifest["symbol"])
    check_sass_consistency(sass_text, manifest["target_arch"], manifest["symbol"])

    if mode == "gpu":
        for label, text in (("kernel.ptx", ptx_text), ("nvidia_smi_q.txt", smi_text), ("cuobjdump_sass.txt", sass_text)):
            need(SELF_TEST_SENTINEL not in text, f"{label} contains self-test sentinel in gpu mode")
        need(SELF_TEST_SENTINEL.encode("ascii") not in cubin_bytes, "kernel.cubin contains self-test sentinel in gpu mode")
        need(SELF_TEST_SENTINEL not in hw["product_name"], "manifest.hardware.product_name contains self-test sentinel in gpu mode")

        # Genuine ELF64 EM_CUDA binary + exact STT_FUNC symbol check.
        check_cubin_elf(cubin_bytes, manifest["symbol"])

        # Optional pinned canonical cubin hash check if registered on main.
        canonical_cubins = load_canonical_cubins(repo_root)
        pin_key = f"{kernel_id}@{manifest['target_arch']}@{manifest['cuda_toolkit_version']}"
        if pin_key in canonical_cubins:
            need(manifest["artifacts"]["cubin"]["sha256"] == canonical_cubins[pin_key],
                 f"kernel.cubin SHA-256 does not match pinned canonical cubin for {pin_key}")

        need(GPU_UUID_RE.fullmatch(hw["gpu_uuid"]) is not None
             and hw["gpu_uuid"].lower() != "gpu-00000000-0000-0000-0000-000000000000",
             f"invalid or placeholder GPU UUID in gpu mode: {hw['gpu_uuid']!r}")

        smi_parsed = parse_nvidia_smi_q(smi_text)
        need(len(smi_parsed["gpus"]) == 1,
             f"nvidia_smi_q.txt must describe exactly 1 GPU block, found {len(smi_parsed['gpus'])}")
        smi_gpu = smi_parsed["gpus"][0]
        need(smi_parsed["driver_version"] == hw["driver_version"],
             f"nvidia_smi_q.txt driver_version ({smi_parsed['driver_version']!r}) != manifest ({hw['driver_version']!r})")
        for field in ("product_name", "vbios_version"):
            need(field in smi_gpu and smi_gpu[field] == hw[field],
                 f"nvidia_smi_q.txt {field} ({smi_gpu.get(field)!r}) != manifest.hardware.{field} ({hw[field]!r})")
        need("gpu_uuid" in smi_gpu and smi_gpu["gpu_uuid"].lower() == hw["gpu_uuid"].lower(),
             f"nvidia_smi_q.txt gpu_uuid ({smi_gpu.get('gpu_uuid')!r}) != manifest.hardware.gpu_uuid ({hw['gpu_uuid']!r})")

        if "product_architecture" in smi_gpu and target_major in ARCH_FAMILY_NAMES:
            arch_label = smi_gpu["product_architecture"].strip().lower()
            need(arch_label in ARCH_FAMILY_NAMES[target_major],
                 f"nvidia_smi_q.txt Product Architecture ({smi_gpu['product_architecture']!r}) contradicts {manifest['target_arch']}")

        need(device_props["warp_size"] == 32, f"device_props.warp_size must be 32, got {device_props['warp_size']}")
        need(device_props["multi_processor_count"] >= 1, "device_props.multi_processor_count must be >= 1")
        need(device_props["total_global_mem"] >= 1024 * 1024 * 1024,
             "device_props.total_global_mem must be >= 1 GiB in gpu mode")
        need(device_props["shared_mem_per_block"] >= 16384,
             "device_props.shared_mem_per_block must be >= 16384 in gpu mode")

    # 8. Recompute expected batch fingerprints on CPU (real compiled emulator when provided!).
    if emulator_bin is not None:
        expected_batches = recompute_via_emulator_bin(emulator_bin, challenge["seed_hex"], batch_count)
        emulator_source = "compiled-emu-runner"
    else:
        expected_batches = compute_expected_batches(kernel_id, challenge["seed_hex"], batch_count)
        emulator_source = "python-reference"

    mismatches: list[dict[str, Any]] = []
    timings_sig: list[float] = []
    for i, (got, exp) in enumerate(zip(batch_rows, expected_batches)):
        row = check_exact_keys(got, {"batch_index", "output_bytes", "output_sha256", "elapsed_ms"}, set(), f"batches[{i}]")
        need(type(row["batch_index"]) is int and row["batch_index"] == i, f"batches[{i}].batch_index != {i}")
        need(type(row["output_bytes"]) is int and row["output_bytes"] == exp["output_bytes"], f"batches[{i}].output_bytes mismatch")
        need(isinstance(row["output_sha256"], str) and SHA256_RE.fullmatch(row["output_sha256"]) is not None,
             f"batches[{i}].output_sha256 is not valid SHA-256")
        ms = check_exact_number(row["elapsed_ms"], f"batches[{i}].elapsed_ms", min_val=0.0)
        timings_sig.append(ms)
        if row["output_sha256"] != exp["output_sha256"]:
            mismatches.append({
                "batch_index": i,
                "bundle_sha256": row["output_sha256"],
                "emulator_sha256": exp["output_sha256"],
            })

    verdict_status = "DISAGREES" if mismatches else "AGREES"
    return {
        "bundle": str(bundle_dir),
        "status": verdict_status,
        "mode": mode,
        "is_real_gpu": mode == "gpu",
        "kernel_id": kernel_id,
        "target_arch": manifest["target_arch"],
        "contributor": contributor,
        "account_key": account_key,
        "key_fingerprint": key_fingerprint,
        "gpu_uuid": hw["gpu_uuid"].lower(),
        "product_name": hw["product_name"],
        "driver_version": hw["driver_version"],
        "cuda_toolkit_version": manifest["cuda_toolkit_version"],
        "challenge_id": challenge["challenge_id"],
        "challenge_comment_id": comment_id,
        "batches_sha256": receipt["batches_sha256"],
        "batches_verified": batch_count,
        "emulator_source": emulator_source,
        "mismatched_batches": mismatches,
        "optional_artifacts": optional_present,
        "cc_attestation_unverified_file_present": "cc_attestation" in optional_present,
    }


def max_independent_bundles(items: list[dict[str, Any]]) -> int:
    """Exact maximum independent set size where two bundles are independent iff
    they have distinct account_key, distinct key_fingerprint, AND distinct gpu_uuid."""
    n = len(items)
    if n <= 1:
        return n

    best = 0
    used_accounts: set[str] = set()
    used_keys: set[str] = set()
    used_uuids: set[str] = set()

    def dfs(idx: int, chosen: int) -> None:
        nonlocal best
        if chosen > best:
            best = chosen
        if chosen + (n - idx) <= best:
            return
        for j in range(idx, n):
            acc = items[j]["account_key"]
            kfp = items[j]["key_fingerprint"]
            uid = items[j]["gpu_uuid"]
            if acc not in used_accounts and kfp not in used_keys and uid not in used_uuids:
                used_accounts.add(acc)
                used_keys.add(kfp)
                used_uuids.add(uid)
                dfs(j + 1, chosen + 1)
                used_accounts.remove(acc)
                used_keys.remove(kfp)
                used_uuids.remove(uid)

    dfs(0, 0)
    return best


def enforce_cross_bundle_uniqueness(results: list[dict[str, Any]]) -> None:
    """Reject reused challenge_id, reused challenge_comment_id, or cloned batches_sha256."""
    seen_challenge_ids: dict[str, str] = {}
    seen_comment_ids: dict[int, str] = {}
    seen_batches: dict[str, str] = {}

    for idx, r in enumerate(results):
        if r["status"] == "INVALID" or not r.get("is_real_gpu"):
            continue
        bname = Path(r["bundle"]).name
        cid = r["challenge_id"]
        if cid in seen_challenge_ids:
            results[idx] = {"bundle": r["bundle"], "status": "INVALID",
                            "error": f"challenge_id {cid!r} already redeemed by {seen_challenge_ids[cid]}"}
            continue
        cmid = r.get("challenge_comment_id")
        if cmid is not None and cmid in seen_comment_ids:
            results[idx] = {"bundle": r["bundle"], "status": "INVALID",
                            "error": f"challenge_comment_id {cmid} already redeemed by {seen_comment_ids[cmid]}"}
            continue
        bsha = r["batches_sha256"]
        if bsha in seen_batches:
            results[idx] = {"bundle": r["bundle"], "status": "INVALID",
                            "error": f"duplicate batches_sha256 cloned from {seen_batches[bsha]}"}
            continue
        seen_challenge_ids[cid] = bname
        if cmid is not None:
            seen_comment_ids[cmid] = bname
        seen_batches[bsha] = bname


def compute_trust_levels(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-(kernel_id, target_arch) trust levels from AGREES bundles."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    disagree_counts: dict[str, int] = defaultdict(int)
    for r in results:
        if r["status"] == "DISAGREES":
            disagree_counts[f"{r['kernel_id']}@{r['target_arch']}"] += 1
        if r["status"] != "AGREES":
            continue
        key = f"{r['kernel_id']}@{r['target_arch']}"
        grouped[key].append(r)

    all_targets = sorted(set(grouped.keys()) | set(disagree_counts.keys()))
    summary: dict[str, dict[str, Any]] = {}
    for key in all_targets:
        items = grouped.get(key, [])
        gpu_items = [x for x in items if x["is_real_gpu"]]
        disagrees = disagree_counts.get(key, 0)
        if not gpu_items:
            level = "disagreement-reported" if disagrees > 0 else "self-test"
            summary[key] = {
                "trust_level": level,
                "real_gpu_agrees": 0,
                "real_gpu_disagrees": disagrees,
                "independent_count": 0,
                "maintainer_reproduced": False,
            }
            continue

        maintainer_repro = any(x["contributor"] in TRUSTED_MAINTAINERS for x in gpu_items)
        indep = max_independent_bundles(gpu_items)
        if disagrees > 0:
            level = "disagreement-reported"
        elif maintainer_repro and indep >= 2:
            level = "maintainer-reproduced+cross-validated"
        elif maintainer_repro:
            level = "maintainer-reproduced"
        elif indep >= 2:
            level = "cross-validated"
        else:
            level = "single-attested"

        summary[key] = {
            "trust_level": level,
            "real_gpu_agrees": len(gpu_items),
            "real_gpu_disagrees": disagrees,
            "independent_count": indep,
            "maintainer_reproduced": maintainer_repro,
        }
    return summary


def format_markdown(results: list[dict[str, Any]], trust: dict[str, dict[str, Any]]) -> str:
    lines = ["## Hardware Evidence Verification Report", ""]
    if not results:
        lines.append("No hardware evidence bundles found.")
        return "\n".join(lines) + "\n"

    lines.append("| Bundle | Verdict | Mode | Kernel | Arch | Contributor | GPU | Batches | Emulator |")
    lines.append("|---|---|---|---|---|---|---|---:|---|")
    for r in results:
        name = md_escape(Path(r["bundle"]).name)
        status = md_escape(r["status"])
        if r["status"] in ("AGREES", "DISAGREES"):
            lines.append(
                f"| {name} | {status} | {md_escape(r['mode'])} | {md_escape(r['kernel_id'])} | "
                f"{md_escape(r['target_arch'])} | {md_escape(r['contributor'])} | "
                f"{md_escape(r['product_name'])} | {r['batches_verified']} | {md_escape(r['emulator_source'])} |"
            )
        else:
            lines.append(f"| {name} | INVALID | - | - | - | - | {md_escape(r.get('error', 'unknown error'), 140)} | - | - |")

    disagrees = [r for r in results if r["status"] == "DISAGREES"]
    if disagrees:
        lines.extend(["", "### Hardware Disagreements (Potential Emulator Bugs)", ""])
        for r in disagrees:
            name = md_escape(Path(r["bundle"]).name)
            lines.append(
                f"- **{name}** ({md_escape(r['kernel_id'])}@{md_escape(r['target_arch'])} by "
                f"{md_escape(r['contributor'])} on {md_escape(r['product_name'])}): "
                f"{len(r['mismatched_batches'])}/{r['batches_verified']} batches disagreed with {md_escape(r['emulator_source'])}"
            )
            for m in r["mismatched_batches"][:5]:
                lines.append(
                    f"  - batch {m['batch_index']}: bundle={m['bundle_sha256'][:16]}... emulator={m['emulator_sha256'][:16]}..."
                )

    if trust:
        lines.extend(["", "### Trust Levels", ""])
        lines.append("| Target | Trust Level | Real GPU Agrees | Disagrees | Independent Sets | Maintainer Repro |")
        lines.append("|---|---|---:|---:|---:|---|")
        for target, info in sorted(trust.items()):
            repro = "yes" if info["maintainer_reproduced"] else "no"
            lines.append(
                f"| {md_escape(target)} | {md_escape(info['trust_level'])} | {info['real_gpu_agrees']} | "
                f"{info['real_gpu_disagrees']} | {info['independent_count']} | {repro} |"
            )
    return "\n".join(lines) + "\n"


def discover_bundles_strict(scan_root: Path, include_examples: bool) -> tuple[list[Path], list[dict[str, Any]]]:
    """Discover bundles under scan_root without silently skipping malformed or symlinked dirs."""
    need(scan_root.exists() and scan_root.is_dir(), f"--scan path does not exist or is not a directory: {scan_root}")
    bundles: list[Path] = []
    errors: list[dict[str, Any]] = []

    def walk(cur: Path) -> None:
        for entry in sorted(cur.iterdir()):
            rel = entry.relative_to(scan_root)
            # Only skip the single top-level examples/ directory.
            if not include_examples and len(rel.parts) == 1 and rel.parts[0] == "examples":
                continue
            if entry.is_symlink():
                errors.append({"bundle": str(entry), "status": "INVALID", "error": f"symlink not allowed under scan root: {rel}"})
                continue
            if not entry.is_dir():
                continue
            child_names = {c.name for c in entry.iterdir()}
            child_names_lower = {c.lower() for c in child_names}
            if "receipt.json" in child_names:
                bundles.append(entry)
            elif child_names_lower & EVIDENCE_HINT_FILES:
                errors.append({"bundle": str(entry), "status": "INVALID",
                               "error": f"evidence directory missing exact receipt.json: {rel}"})
            else:
                walk(entry)

    walk(scan_root)
    return bundles, errors


def check_bundle_layout(bundle_dir: Path, scan_root: Path, verdict: dict[str, Any]) -> None:
    """Enforce canonical layout <scan_root>/<kernel_id>/<target_arch>/<contributor>-<id>/ for GPU bundles."""
    if not verdict.get("is_real_gpu"):
        return
    rel = bundle_dir.resolve().relative_to(scan_root.resolve())
    need(len(rel.parts) == 3,
         f"bundle path {rel} must match <kernel_id>/<target_arch>/<contributor>-<id>")
    dir_kernel, dir_arch, dir_leaf = rel.parts
    need(dir_kernel == verdict["kernel_id"],
         f"bundle directory kernel {dir_kernel!r} != receipt.kernel_id {verdict['kernel_id']!r}")
    need(dir_arch == verdict["target_arch"],
         f"bundle directory arch {dir_arch!r} != receipt.target_arch {verdict['target_arch']!r}")
    prefix = verdict["contributor"].lower() + "-"
    need(dir_leaf.lower().startswith(prefix),
         f"bundle directory {dir_leaf!r} must start with contributor prefix {prefix!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify cuda-emulator hardware validation evidence bundles")
    p.add_argument("bundles", nargs="*", help="Bundle directories to verify")
    p.add_argument("--scan", help="Scan a directory tree for bundles")
    p.add_argument("--include-examples", action="store_true", help="Include top-level examples/ when using --scan")
    p.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    p.add_argument("--allowed-signers", help="Local ssh-keygen allowed_signers file (offline/test mode)")
    p.add_argument("--allow-self-test", action="store_true", help="Allow mode=self-test bundles")
    p.add_argument("--require-real-gpu", action="store_true", help="Reject any self-test bundle")
    p.add_argument("--offline-no-github", action="store_true", help="Disable online GitHub challenge verification (offline tests only)")
    p.add_argument("--enforce-live-expiry", action="store_true", help="Require challenges to be unexpired relative to current UTC time")
    p.add_argument("--repo-slug", default="0x666c6f/cuda-emulator")
    p.add_argument("--emulator-bin", help="Compiled emu_runner binary (recommended; required in CI)")
    p.add_argument("--json-out", help="Write structured JSON report to path")
    p.add_argument("--markdown-out", help="Write Markdown report to path")
    args = p.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    allowed_signers = Path(args.allowed_signers).resolve() if args.allowed_signers else None
    emu_bin = Path(args.emulator_bin).resolve() if args.emulator_bin else None
    verify_gh = not args.offline_no_github

    results: list[dict[str, Any]] = []
    bundle_dirs: list[tuple[Path, Path | None]] = [(Path(b).resolve(), None) for b in args.bundles]
    if args.scan:
        scan_root = Path(args.scan).resolve()
        try:
            found, scan_errors = discover_bundles_strict(scan_root, args.include_examples)
            results.extend(scan_errors)
            bundle_dirs.extend((b, scan_root) for b in found)
        except EvidenceError as exc:
            results.append({"bundle": str(scan_root), "status": "INVALID", "error": str(exc)})

    for bdir, scan_root in bundle_dirs:
        try:
            verdict = verify_bundle(
                bdir,
                repo_root=repo_root,
                allowed_signers=allowed_signers,
                allow_self_test=args.allow_self_test,
                require_real_gpu=args.require_real_gpu,
                verify_github_challenge=verify_gh,
                enforce_live_expiry=args.enforce_live_expiry,
                repo_slug=args.repo_slug,
                emulator_bin=emu_bin,
            )
            if scan_root is not None:
                check_bundle_layout(bdir, scan_root, verdict)
            results.append(verdict)
        except EvidenceError as exc:
            results.append({"bundle": str(bdir), "status": "INVALID", "error": str(exc)})

    enforce_cross_bundle_uniqueness(results)
    trust = compute_trust_levels(results)
    has_invalid = any(r["status"] == "INVALID" for r in results)
    has_disagrees = any(r["status"] == "DISAGREES" for r in results)
    report = {
        "ok": not has_invalid,
        "has_disagreements": has_disagrees,
        "results": results,
        "trust": trust,
    }
    md = format_markdown(results, trust)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)

    if has_invalid:
        return 1
    if has_disagrees:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
