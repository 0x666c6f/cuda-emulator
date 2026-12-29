# SPDX-License-Identifier: Apache-2.0
"""Record the CUDA compiler acceptance matrix without executing GPU code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

TILE = "auto tile = cg::tiled_partition<32>(block); "
CHECK_RESULTS = """
static_assert(std::is_same_v<decltype(a), cg::coalesced_group>);
static_assert(std::is_same_v<decltype(b), cg::coalesced_group>);
"""
CASES = (
    ("coalesced parent",
     "auto g = cg::coalesced_threads(); auto a = cg::binary_partition(g, true); "
     "auto b = cg::labeled_partition(g, 1ull << 40);" + CHECK_RESULTS, None),
    ("typed tile", TILE + "auto a = cg::binary_partition(tile, true); "
     "auto b = cg::labeled_partition(tile, -1);" + CHECK_RESULTS, None),
    ("size-erased tile", TILE + "cg::thread_block_tile<32> e = tile; "
     "auto a = cg::binary_partition(e, true); auto b = cg::labeled_partition(e, 1);" + CHECK_RESULTS, None),
    ("pointer label", TILE + "__shared__ int tags[2]; "
     "(void)cg::labeled_partition(tile, tags + threadIdx.x % 2);", None),
    ("block parent", "(void)cg::binary_partition(block, true);", "no instance of overloaded function"),
    ("generic parent", "cg::thread_group e = block; (void)cg::labeled_partition(e, 1);",
     "no instance of overloaded function"),
    ("floating label", TILE + "(void)cg::labeled_partition(tile, 2.0f);", "integral or pointer type"),
    ("multi-warp binary", "auto t = cg::tiled_partition<64>(block); (void)cg::binary_partition(t, true);",
     "Binary partition is available"),
    ("multi-warp labeled", "auto t = cg::tiled_partition<64>(block); (void)cg::labeled_partition(t, 6);",
     "Labeled partition is available"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="/usr/local/cuda-13.5/bin/nvcc")
    parser.add_argument("--launcher")
    args = parser.parse_args()
    base = ([args.launcher] if args.launcher else []) + [args.nvcc]
    version = subprocess.check_output([args.nvcc, "--version"], text=True)
    print(next(line for line in version.splitlines() if "release" in line) + " (sm_121a)")
    print("case\tresult\tchecked diagnostic fragment")

    with TemporaryDirectory() as work:
        def probe(item):
            i, (name, body, rejected) = item
            src = Path(work) / f"case{i}.cu"
            src.write_text(
                "#include <cooperative_groups.h>\n#include <type_traits>\n"
                "namespace cg = cooperative_groups;\n"
                "__global__ void probe() { auto block = cg::this_thread_block();\n"
                + body + "\n}\n"
            )
            result = subprocess.run(
                base + ["-std=c++17", "-arch=sm_121a", "-c", str(src), "-o", str(src.with_suffix(".o"))],
                capture_output=True, text=True, timeout=60,
            )
            expected = (result.returncode != 0 and rejected in result.stderr
                        if rejected else result.returncode == 0)
            if not expected:
                raise RuntimeError(f"{name}: {result.stderr}")
            return f"{name}\t{'rejected' if rejected else 'accepted'}\t{rejected or ''}".rstrip()

        with ThreadPoolExecutor(max_workers=4) as pool:
            for report in pool.map(probe, enumerate(CASES)):
                print(report)


if __name__ == "__main__":
    main()
