"""Shared primitives, strict schemas, ELF cubin checks, PRNG, and parsers."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import CHALLENGE_DOMAIN, SCHEMA_VERSION

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SEED_HEX_RE = re.compile(r"^[0-9a-f]{16}$")
NONCE_HEX_RE = re.compile(r"^[0-9a-f]{32,128}$")
CHALLENGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
BUNDLE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ARCH_RE = re.compile(r"^sm_([0-9]{2,3})([af])?$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
TOOLKIT_VER_RE = re.compile(r"^[0-9]{1,2}\.[0-9]{1,2}(?:\.[0-9]{1,3})?$")
SAFE_BUILD_FLAG_RE = re.compile(
    r"^(?:-arch=sm_[0-9]{2,3}[af]?|-O[0-3]|--ftz=(?:true|false)|--prec-div=(?:true|false)|--prec-sqrt=(?:true|false)|-lineinfo)$"
)
SELF_TEST_SENTINEL = "SELF-TEST-NOT-REAL-HARDWARE"

ALLOWED_ARCHS = frozenset({
    "sm_70", "sm_75",
    "sm_80", "sm_86", "sm_89",
    "sm_90", "sm_90a",
    "sm_100", "sm_100a",
    "sm_120", "sm_120a",
    "sm_121", "sm_121a",
})

ARCH_FAMILY_NAMES: dict[int, set[str]] = {
    7: {"volta", "turing"},
    8: {"ampere", "ada", "ada lovelace"},
    9: {"hopper"},
    10: {"blackwell"},
    12: {"blackwell"},
}

MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_CUBIN_BYTES = 32 * 1024 * 1024
MAX_BATCHES = 4096
MAX_CHALLENGE_LIFETIME_DAYS = 14

EM_CUDA = 190
ELFCLASS64 = 2
ELFDATA2LSB = 1
SHT_SYMTAB = 2
STT_FUNC = 2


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


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        need(k not in out, f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def parse_json_strict_text(raw: str, label: str) -> Any:
    try:
        return json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except EvidenceError:
        raise
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"{label} is not valid JSON: {exc}") from exc


def read_bytes_bounded(path: Path, max_bytes: int, label: str) -> bytes:
    try:
        st = path.stat()
    except OSError as exc:
        raise EvidenceError(f"cannot stat {label}: {exc}") from exc
    need(st.st_size <= max_bytes, f"{label} exceeds size limit ({st.st_size} > {max_bytes} bytes)")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise EvidenceError(f"cannot read {label}: {exc}") from exc


def load_json_strict(path: Path, label: str) -> Any:
    raw = read_bytes_bounded(path, MAX_JSON_BYTES, label)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvidenceError(f"{label} is not valid UTF-8: {exc}") from exc
    return parse_json_strict_text(text, label)


def check_exact_int(val: Any, label: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    need(type(val) is int, f"{label} must be an integer, got {type(val).__name__}")
    if min_val is not None:
        need(val >= min_val, f"{label} must be >= {min_val}, got {val}")
    if max_val is not None:
        need(val <= max_val, f"{label} must be <= {max_val}, got {val}")
    return val


def check_exact_number(val: Any, label: str, *, min_val: float | None = None) -> float:
    need(type(val) in (int, float), f"{label} must be a number, got {type(val).__name__}")
    f = float(val)
    need(math.isfinite(f), f"{label} must be finite")
    if min_val is not None:
        need(f >= min_val, f"{label} must be >= {min_val}, got {f}")
    return f


def check_exact_int_list(val: Any, expected: list[int], label: str) -> None:
    need(isinstance(val, list) and len(val) == len(expected), f"{label} must be a list of {len(expected)} integers")
    for idx, (got, exp) in enumerate(zip(val, expected)):
        need(type(got) is int and got == exp, f"{label}[{idx}] must be integer {exp}, got {got!r} ({type(got).__name__})")


def parse_iso8601(value: Any, label: str) -> datetime:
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


def check_safe_relpath(rel: Any, root: Path, label: str) -> Path:
    need(isinstance(rel, str) and rel != "", f"{label} must be a non-empty relative path")
    p = Path(rel)
    need(not p.is_absolute(), f"{label} must be relative, got {rel!r}")
    need(".." not in p.parts, f"{label} must not contain '..': {rel!r}")
    full = root / p
    need(full.exists(), f"{label} does not exist: {rel}")
    need(not full.is_symlink(), f"{label} must not be a symlink: {rel}")
    # Also ensure no parent directory component inside root is a symlink.
    cur = root
    for part in p.parts:
        cur = cur / part
        need(not cur.is_symlink(), f"{label} traverses a symlink: {rel}")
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


def derive_challenge_seed(
    *,
    challenge_id: str,
    kernel_id: str,
    target_arch: str,
    recipient: str,
    nonce: str,
) -> str:
    """Derive canonical 64-bit hex seed via unambiguous canonical JSON (no delimiter collisions)."""
    obj = {
        "domain": CHALLENGE_DOMAIN,
        "challenge_id": challenge_id,
        "kernel_id": kernel_id,
        "target_arch": target_arch,
        "recipient": recipient.lower(),
        "nonce": nonce.lower(),
    }
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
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
        "symbol": "_Z9block_sumPKjPj",
        "unmangled_name": "block_sum",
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
    need(isinstance(seed_hex, str) and SEED_HEX_RE.fullmatch(seed_hex) is not None, f"invalid seed_hex: {seed_hex!r}")
    check_exact_int(batch_count, "batch_count", min_val=1, max_val=MAX_BATCHES)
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


def parse_nvidia_smi_q(text: str) -> dict[str, Any]:
    """O(n) line-by-line parser for nvidia-smi -q output (immune to regex backtracking)."""
    driver_version: str | None = None
    gpus: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("GPU ") and ":" in stripped and not line.startswith(" "):
            current = {}
            gpus.append(current)
            continue
        if ":" not in stripped:
            continue
        key, _, val = stripped.partition(":")
        k = key.strip()
        v = val.strip()
        if k == "Driver Version" and driver_version is None:
            driver_version = v
        elif current is not None:
            if k == "Product Name" and "product_name" not in current:
                current["product_name"] = v
            elif k == "Product Architecture" and "product_architecture" not in current:
                current["product_architecture"] = v
            elif k == "GPU UUID" and "gpu_uuid" not in current:
                current["gpu_uuid"] = v
            elif k == "VBIOS Version" and "vbios_version" not in current:
                current["vbios_version"] = v

    return {"driver_version": driver_version, "gpus": gpus}


def parse_target_arch(target_arch: Any) -> tuple[int, int, str]:
    """Parse and validate target_arch against known NVIDIA SM architectures."""
    need(isinstance(target_arch, str), f"target_arch must be a string, got {type(target_arch).__name__}")
    need(target_arch in ALLOWED_ARCHS, f"unsupported or unknown target_arch: {target_arch!r}")
    m = ARCH_RE.fullmatch(target_arch)
    need(m is not None, f"invalid target_arch: {target_arch!r}")
    digits = m.group(1)
    suffix = m.group(2) or ""
    major = int(digits[:-1])
    minor = int(digits[-1])
    return major, minor, suffix


def check_ptx_consistency(ptx_text: str, target_arch: str, symbol: str) -> None:
    """Verify PTX header directives and exact .entry symbol declaration."""
    need(isinstance(ptx_text, str) and len(ptx_text.strip()) > 0, "kernel.ptx is empty")
    major, minor, _ = parse_target_arch(target_arch)
    base_arch = f"sm_{major}{minor}"
    has_version = False
    has_target = False
    has_entry = False
    entry_re = re.compile(rf"^\s*\.(?:visible\s+)?\.entry\s+{re.escape(symbol)}(?:\s*\(|\s*$)")
    for line in ptx_text.splitlines():
        s = line.strip()
        if s.startswith(".version "):
            has_version = True
        elif s.startswith(".target "):
            targets = {tok.strip().rstrip(",") for tok in s[len(".target "):].split()}
            if target_arch in targets or base_arch in targets:
                has_target = True
        elif entry_re.match(line):
            has_entry = True
    need(has_version, "kernel.ptx is missing .version directive")
    need(has_target, f"kernel.ptx is missing .target directive for {target_arch} / {base_arch}")
    need(has_entry, f"kernel.ptx does not declare .entry {symbol}")


def check_cubin_elf(cubin_bytes: bytes, symbol: str) -> list[str]:
    """Parse 64-bit little-endian EM_CUDA ELF cubin and verify exact STT_FUNC symbol presence."""
    need(len(cubin_bytes) >= 64, "kernel.cubin is too small to be an ELF64 binary")
    need(cubin_bytes[:4] == b"\x7fELF", "kernel.cubin does not have ELF magic bytes")
    need(cubin_bytes[4] == ELFCLASS64, f"kernel.cubin must be ELF64 (class=2), got {cubin_bytes[4]}")
    need(cubin_bytes[5] == ELFDATA2LSB, f"kernel.cubin must be little-endian ELF (data=1), got {cubin_bytes[5]}")

    e_machine = struct.unpack_from("<H", cubin_bytes, 18)[0]
    need(e_machine == EM_CUDA, f"kernel.cubin e_machine must be EM_CUDA ({EM_CUDA}), got {e_machine}")

    e_shoff = struct.unpack_from("<Q", cubin_bytes, 40)[0]
    e_shentsize = struct.unpack_from("<H", cubin_bytes, 58)[0]
    e_shnum = struct.unpack_from("<H", cubin_bytes, 60)[0]
    need(e_shoff > 0 and e_shentsize >= 64 and e_shnum > 0, "kernel.cubin has no valid ELF section header table")
    need(e_shoff + e_shentsize * e_shnum <= len(cubin_bytes), "kernel.cubin section header table out of bounds")

    sections: list[tuple[int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_type = struct.unpack_from("<I", cubin_bytes, off + 4)[0]
        sh_offset = struct.unpack_from("<Q", cubin_bytes, off + 24)[0]
        sh_size = struct.unpack_from("<Q", cubin_bytes, off + 32)[0]
        sh_link = struct.unpack_from("<I", cubin_bytes, off + 40)[0]
        sh_entsize = struct.unpack_from("<Q", cubin_bytes, off + 56)[0]
        sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    func_symbols: list[str] = []
    for sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type != SHT_SYMTAB:
            continue
        need(sh_entsize >= 24, "kernel.cubin SHT_SYMTAB has invalid sh_entsize")
        need(sh_offset + sh_size <= len(cubin_bytes), "kernel.cubin SHT_SYMTAB out of bounds")
        need(sh_link < len(sections), "kernel.cubin SHT_SYMTAB has invalid sh_link")
        _, str_off, str_size, _, _ = sections[sh_link]
        need(str_off + str_size <= len(cubin_bytes), "kernel.cubin SHT_STRTAB out of bounds")
        strtab = cubin_bytes[str_off : str_off + str_size]

        count = sh_size // sh_entsize
        for idx in range(count):
            sym_off = sh_offset + idx * sh_entsize
            st_name = struct.unpack_from("<I", cubin_bytes, sym_off)[0]
            st_info = cubin_bytes[sym_off + 4]
            if (st_info & 0x0F) != STT_FUNC:
                continue
            if st_name < len(strtab):
                end = strtab.find(b"\x00", st_name)
                raw_name = strtab[st_name:] if end == -1 else strtab[st_name:end]
                func_symbols.append(raw_name.decode("ascii", errors="replace"))

    need(
        symbol in func_symbols,
        f"kernel.cubin ELF .symtab does not export STT_FUNC symbol {symbol!r} (found: {func_symbols[:10]})",
    )
    return func_symbols


def check_sass_consistency(sass_text: str, target_arch: str, symbol: str) -> None:
    """Verify cuobjdump -sass output has valid arch header, exact Function line, and SASS instructions."""
    need(isinstance(sass_text, str) and len(sass_text.strip()) > 0, "cuobjdump_sass.txt is empty")
    major, minor, _ = parse_target_arch(target_arch)
    base_arch = f"sm_{major}{minor}"

    has_code_header = False
    has_function_line = False
    has_instruction = False
    code_re = re.compile(rf"^\s*code for ({re.escape(base_arch)}|{re.escape(target_arch)})\s*$")
    func_re = re.compile(rf"^\s*Function\s*:\s*{re.escape(symbol)}\s*$")
    insn_re = re.compile(r"^\s*/\*[0-9a-fA-F]{4,8}\*/\s+\S+")

    for line in sass_text.splitlines():
        if code_re.match(line):
            has_code_header = True
        elif func_re.match(line):
            has_function_line = True
        elif insn_re.match(line):
            has_instruction = True

    need(has_code_header, f"cuobjdump_sass.txt is missing 'code for {base_arch}' header line")
    need(has_function_line, f"cuobjdump_sass.txt is missing exact 'Function : {symbol}' line")
    need(has_instruction, "cuobjdump_sass.txt contains no disassembled SASS instruction lines")


def check_schema_version(value: Any, label: str) -> None:
    need(value == SCHEMA_VERSION, f"{label}.schema must be {SCHEMA_VERSION!r}, got {value!r}")


def md_escape(value: Any, max_len: int = 80) -> str:
    """Escape untrusted text before placing it inside a GitHub Markdown table cell."""
    s = str(value)
    # Strip control characters and collapse newlines/tabs into spaces.
    cleaned = "".join(ch if (32 <= ord(ch) <= 126) else " " for ch in s)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    for ch in ("\\", "|", "`", "*", "_", "[", "]", "<", ">", "#"):
        cleaned = cleaned.replace(ch, "\\" + ch)
    return cleaned
