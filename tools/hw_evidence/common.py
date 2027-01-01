"""Shared primitives, schema checks, PRNG, and parsers for hardware evidence bundles."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import CHALLENGE_DOMAIN, SCHEMA_VERSION

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SEED_HEX_RE = re.compile(r"^[0-9a-f]{16}$")
ARCH_RE = re.compile(r"^sm_([0-9]{2,3})([af])?$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
GPU_UUID_RE = re.compile(r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
SELF_TEST_SENTINEL = "SELF-TEST-NOT-REAL-HARDWARE"


class EvidenceError(Exception):
    """Raised when a hardware evidence bundle fails validation."""


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise EvidenceError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("utf-8")


def parse_iso8601(value: str, label: str) -> datetime:
    need(isinstance(value, str) and value.strip() != "", f"{label} must be a non-empty ISO-8601 string")
    raw = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise EvidenceError(f"{label} is not a valid ISO-8601 timestamp: {value!r}") from exc
    need(dt.tzinfo is not None, f"{label} must include an explicit timezone offset or Z")
    return dt.astimezone(timezone.utc)


def check_exact_keys(obj: Any, required: set[str], optional: set[str], label: str) -> dict[str, Any]:
    need(isinstance(obj, dict), f"{label} must be a JSON object")
    keys = set(obj.keys())
    missing = sorted(required - keys)
    extra = sorted(keys - (required | optional))
    need(not missing, f"{label} is missing required fields: {missing}")
    need(not extra, f"{label} has unexpected fields: {extra}")
    return obj


def check_safe_relpath(rel: str, root: Path, label: str) -> Path:
    need(isinstance(rel, str) and rel != "", f"{label} must be a non-empty relative path")
    p = Path(rel)
    need(not p.is_absolute(), f"{label} must be relative, got {rel!r}")
    need(".." not in p.parts, f"{label} must not contain '..': {rel!r}")
    full = root / p
    need(full.exists(), f"{label} does not exist: {rel}")
    need(not full.is_symlink(), f"{label} must not be a symlink: {rel}")
    resolved_root = root.resolve()
    resolved_full = full.resolve()
    try:
        resolved_full.relative_to(resolved_root)
    except ValueError as exc:
        raise EvidenceError(f"{label} escapes bundle root: {rel}") from exc
    return full


def splitmix64_next(state: int) -> tuple[int, int]:
    """Advance SplitMix64 state and return (next_state, output_u64)."""
    mask = 0xFFFFFFFFFFFFFFFF
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z = (z ^ (z >> 31)) & mask
    return state, z


def batch_seed_u64(seed_u64: int, batch_index: int) -> int:
    """Derive per-batch 64-bit seed deterministically from the challenge seed and batch index."""
    mask = 0xFFFFFFFFFFFFFFFF
    mixed = (seed_u64 ^ ((batch_index + 1) * 0x9E3779B97F4A7C15)) & mask
    _, out = splitmix64_next(mixed)
    return out


def generate_u32_inputs(seed_u64: int, batch_index: int, count: int) -> list[int]:
    """Generate deterministic uint32 inputs for a batch using SplitMix64."""
    state = batch_seed_u64(seed_u64, batch_index)
    out: list[int] = []
    for _ in range(count):
        state, z = splitmix64_next(state)
        out.append(z & 0xFFFFFFFF)
    return out


def derive_challenge_seed(challenge_id: str, kernel_id: str, target_arch: str, nonce: str) -> str:
    """Derive canonical 64-bit hex seed from challenge parameters."""
    payload = f"{CHALLENGE_DOMAIN}:{challenge_id}:{kernel_id}:{target_arch}:{nonce}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def run_block_sum_reference(inputs: list[int], blocks: int = 8, threads: int = 64) -> bytes:
    """Exact functional reference matching examples/quickstart/block_sum.cu (mod 2^32 sums)."""
    need(len(inputs) == blocks * threads, f"expected {blocks * threads} inputs, got {len(inputs)}")
    sums: list[int] = []
    for b in range(blocks):
        base = b * threads
        total = 0
        for t in range(threads):
            total = (total + inputs[base + t]) & 0xFFFFFFFF
        sums.append(total)
    return struct.pack(f"<{blocks}I", *sums)


KERNELS: dict[str, dict[str, Any]] = {
    "block_sum": {
        "source_path": "examples/quickstart/block_sum.cu",
        "symbol": "block_sum",
        "grid": [8, 1, 1],
        "block": [64, 1, 1],
        "shared_bytes": 8,
        "input_dtype": "uint32",
        "input_count": 512,
        "output_dtype": "uint32",
        "output_count": 8,
        "default_batches": 16,
    }
}


def compute_expected_batches(kernel_id: str, seed_hex: str, batch_count: int) -> list[dict[str, Any]]:
    """Recompute deterministic per-batch output fingerprints on CPU."""
    need(kernel_id in KERNELS, f"unknown kernel_id: {kernel_id!r}")
    need(SEED_HEX_RE.fullmatch(seed_hex) is not None, f"invalid seed_hex: {seed_hex!r}")
    need(isinstance(batch_count, int) and batch_count >= 1, "batch_count must be >= 1")
    spec = KERNELS[kernel_id]
    seed_u64 = int(seed_hex, 16)
    results: list[dict[str, Any]] = []
    for idx in range(batch_count):
        if kernel_id == "block_sum":
            inputs = generate_u32_inputs(seed_u64, idx, spec["input_count"])
            out_bytes = run_block_sum_reference(
                inputs,
                blocks=spec["grid"][0],
                threads=spec["block"][0],
            )
        else:
            raise EvidenceError(f"no CPU evaluator registered for kernel_id={kernel_id!r}")
        results.append(
            {
                "batch_index": idx,
                "output_bytes": len(out_bytes),
                "output_sha256": sha256_bytes(out_bytes),
            }
        )
    return results


def parse_nvidia_smi_q(text: str) -> dict[str, str]:
    """Extract key hardware identity fields from nvidia-smi -q output."""
    fields: dict[str, str] = {}
    patterns = {
        "driver_version": re.compile(r"^Driver Version\s*:\s*(.+)$", re.M),
        "product_name": re.compile(r"^\s*Product Name\s*:\s*(.+)$", re.M),
        "gpu_uuid": re.compile(r"^\s*GPU UUID\s*:\s*(.+)$", re.M),
        "vbios_version": re.compile(r"^\s*VBIOS Version\s*:\s*(.+)$", re.M),
    }
    for key, pat in patterns.items():
        m = pat.search(text)
        if m:
            fields[key] = m.group(1).strip()
    return fields


def parse_target_arch(target_arch: str) -> tuple[int, int, str]:
    """Parse sm_XX[a|f] into (major, minor, suffix)."""
    m = ARCH_RE.fullmatch(target_arch)
    need(m is not None, f"invalid target_arch (expected sm_XX[a|f]): {target_arch!r}")
    digits = m.group(1)
    suffix = m.group(2) or ""
    major = int(digits[:-1])
    minor = int(digits[-1])
    return major, minor, suffix


def check_sass_consistency(sass_text: str, target_arch: str, symbol: str) -> None:
    """Verify cuobjdump -sass output references the expected arch and kernel symbol."""
    need(isinstance(sass_text, str) and len(sass_text.strip()) > 0, "cuobjdump_sass.txt is empty")
    major, minor, _ = parse_target_arch(target_arch)
    base_arch = f"sm_{major}{minor}"
    need(
        base_arch in sass_text or target_arch in sass_text,
        f"cuobjdump_sass.txt does not mention architecture {base_arch} or {target_arch}",
    )
    need(symbol in sass_text, f"cuobjdump_sass.txt does not mention kernel symbol {symbol!r}")
    need("code for sm_" in sass_text or "Function :" in sass_text, "cuobjdump_sass.txt lacks cuobjdump SASS headers")


def check_schema_version(value: Any, label: str) -> None:
    need(value == SCHEMA_VERSION, f"{label}.schema must be {SCHEMA_VERSION!r}, got {value!r}")
