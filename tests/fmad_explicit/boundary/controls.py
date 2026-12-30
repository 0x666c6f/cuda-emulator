"""Reproduce the swapped GB10 capture with two forced installed-consumer builds."""
from pathlib import Path
import struct
import subprocess
import sys

capture, split, fused = map(Path, sys.argv[1:])
for name, expected_changes in (("fp16", 15792), ("bf16", 8624)):
    inputs = (capture / f"{name}.in").read_bytes()
    nominal = (capture / f"{name}.bin").read_bytes()
    swapped = (capture / f"{name}.swap").read_bytes()
    first, second = (subprocess.run([probe.resolve(), name], input=inputs,
                                    capture_output=True, check=True, timeout=15).stdout
                     for probe in (split, fused))
    assert len(inputs) % 12 == 0
    assert len(first) == len(second) == len(nominal) == len(swapped) == len(inputs)//12*16
    replaced_fused = replaced_split = 0
    for i, (a, b, normal, control) in enumerate(zip(
            struct.iter_unpack("<8H", first), struct.iter_unpack("<8H", second),
            struct.iter_unpack("<8H", nominal), struct.iter_unpack("<8H", swapped),
            strict=True)):
        assert a == control[:4] + normal[4:], (name, i, a)
        assert b == normal[:4] + control[4:], (name, i, b)
        replaced_fused += sum(x != y for x, y in zip(a, normal, strict=True))
        replaced_split += sum(x != y for x, y in zip(b, normal, strict=True))
    assert replaced_fused == replaced_split == expected_changes//2
    print(f"{name}: forced split changed {replaced_fused} words; forced fused changed {replaced_split} words")
