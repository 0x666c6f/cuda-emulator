"""Verify both pinned GB10 layouts without normalizing any words."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

words, manifest_path, output = (Path(arg).resolve() for arg in sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
layouts = manifest["layouts"]
assert set(layouts) == {"denominator-first", "numerator-first"}
assert layouts["denominator-first"]["first_operand"] == "denominator"
assert layouts["numerator-first"]["first_operand"] == "numerator"
assert layouts["denominator-first"]["binary_sha256"] != layouts["numerator-first"]["binary_sha256"]

raw = words.read_bytes()
digest = hashlib.sha256(raw).hexdigest()
assert all(digest == layout["capture_sha256"] for layout in layouts.values())
reference = [int(line.split()[-1], 16) for line in raw.splitlines()]
assert len(reference) == manifest["rows_per_layout"] == 576

def run(*arguments):
    text = subprocess.check_output([output / "replay", words, *arguments], text=True, timeout=30)
    return [int(word, 16) for word in text.splitlines()]

def differences(actual):
    return sum(a != b for a, b in zip(actual, reference, strict=True))

counts = {name: len(reference) - differences(run()) for name in layouts}
assert all(count == len(reference) for count in counts.values())
wrong_nan = run("--wrong-nan")
finite_bit = run("--finite-bit")
assert differences(wrong_nan) == 210
assert differences(finite_bit) == 1
rows = [line.split() for line in raw.splitlines()]
for i, (expected, actual) in enumerate(zip(reference, wrong_nan, strict=True)):
    if expected != actual:
        assert (expected & 0x7FFFFFFF) > 0x7F800000
        assert (actual & 0x7FFFFFFF) > 0x7F800000
        assert any((int(word, 16) & 0x7FFFFFFF) > 0x7F800000 for word in rows[i][2:4])
for i, (expected, actual) in enumerate(zip(reference, finite_bit, strict=True)):
    if expected != actual:
        assert rows[i][2:4] == [b"3f800000", b"40400000"]
        assert expected ^ actual == 1

assert json.loads((output / "lowering.json").read_text()) == {"lowered": {"div.rn.f32": 1}, "refused": {}}
print(json.dumps({
    "exact_words_by_layout": counts,
    "wrong_nan_differences": differences(wrong_nan),
    "finite_bit_differences": differences(finite_bit),
}, indent=2))
