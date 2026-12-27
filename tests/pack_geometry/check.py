# SPDX-License-Identifier: Apache-2.0
"""Run the pinned s2_pack method against a CPU call recorder."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HEAD = "eff3b1e192c37b7dc3b488ab34ab483c58a8927a"
TREE = "87f1518fa411f0170a2ec5d301c56be7af2359c8"
CUDA = "crates/sparkplug-cuda/"
TEST = "tests/packed_scales.rs"
DEVICE = "src/device.rs"
PINS = {
    TEST: ("78592e88558791b2ce0ae09b6848482720a957a8",
           "5369633052342a3bc5068bd9ebf6404fe5a2f56615bee940261e6fc21dec0627"),
    DEVICE: ("8227ecd9b9fc67d6976c9759db02329796a08bfb",
             "3e077bb5b5493c93eb20214e40c689fb3efd847bc77ee0b5f87ac521cd67be54"),
}


def sources(root):
    paths = [CUDA + name for name in PINS]
    ids = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD", "HEAD^{tree}",
         *("HEAD:" + path for path in paths)], text=True, timeout=5,
    ).splitlines()
    if ids != [HEAD, TREE, *(blob for blob, _ in PINS.values())]:
        raise ValueError("unexpected Sparkplug revision or blobs")
    data = {}
    for name, (_, digest) in PINS.items():
        raw = (root / CUDA / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("source mismatch: " + name)
        data[name] = raw.decode().splitlines(keepends=True)
    return data


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("expected one occurrence of " + old)
    return source.replace(old, new)


def generate(data):
    test = data[TEST]
    # The pinned test declares N_MID, K_LAT and PLANE, then the two bad weights.
    constants = test[18] + test[19] + test[23]
    prefix, suffix = "    for other in ", " {\n"
    if not test[266].startswith(prefix) or not test[266].endswith(suffix):
        raise ValueError("unexpected case list")
    weights = test[266][len(prefix):-len(suffix)]
    method = "".join(data[DEVICE][514:524])
    fmt = "experts.format != TensorFormat::Mxfp4 as u32"
    shape = "(experts.n, experts.k) != (4096, 768)"
    # Keep the original method intact. Change just the predicate in each named copy.
    methods = [method]
    for name, predicate in [
        ("skip_format", shape),
        ("skip_n", fmt + " || experts.k != 768"),
        ("skip_k", fmt + " || experts.n != 4096"),
        ("either_dimension", fmt + " || (experts.n != 4096 && experts.k != 768)"),
    ]:
        mutant = replace_once(method, fmt + " || " + shape, predicate)
        methods.append(replace_once(mutant, "fn s2_pack(", "fn " + name + "("))
    probe = Path(__file__).with_name("probe.rs").read_text(encoding="utf-8")
    probe = replace_once(probe, "// CONSTANTS", constants)
    probe = replace_once(probe, "    // METHODS", "\n".join(methods))
    return replace_once(probe, "original_cases!(w)", weights)


def main(root):
    source = generate(sources(root))
    with tempfile.TemporaryDirectory(prefix="pack-geometry-") as tmp:
        src, exe = Path(tmp) / "probe.rs", Path(tmp) / "probe"
        src.write_text(source, encoding="utf-8")
        print("probe sha256", hashlib.sha256(src.read_bytes()).hexdigest(), flush=True)
        subprocess.run(["rustc", "--edition=2021", "-Dwarnings", "-Ccodegen-units=1",
                        src, "-o", exe], check=True, timeout=30)
        subprocess.run([exe], check=True, timeout=5)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 check.py SPARKPLUG_ROOT")
    main(Path(sys.argv[1]).resolve(strict=True))
