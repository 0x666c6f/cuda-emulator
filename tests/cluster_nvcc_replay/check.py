# SPDX-License-Identifier: Apache-2.0
"""Compile and replay the retained cluster fixture with the installed `-include nvcc.h` opt-in
against tests/cluster/gb10.json, verify the ordinary package remains opt-in, and catch a wrong-rank control."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLUSTER = ROOT / "tests" / "cluster"
GOLDEN = CLUSTER / "gb10.json"
ORDERS = [
    (12, 1, "ascending", "legacy"),
    (24, 2, "descending", "seeded:4"),
    (40, 3, "seeded:7", "interleaved:3"),
]


def parse_results(data):
    found, at = {}, 0
    while at < len(data):
        name_len, words = struct.unpack_from("<2I", data, at)
        at += 8
        key = data[at:at + name_len].decode()
        at += name_len
        if key in found or at + 4 * words > len(data) or not words:
            sys.exit(f"FAIL damaged replay output at {key!r}")
        found[key] = [words, hashlib.sha256(data[at:at + 4 * words]).hexdigest()]
        at += 4 * words
    return found


def build_consumer(prefix, work, name, extra_opts, src_files):
    src = work / f"src-{name}"
    bld = work / f"bld-{name}"
    src.mkdir()
    for dst_name, content_or_path in src_files.items():
        dst = src / dst_name
        if isinstance(content_or_path, Path):
            shutil.copy2(content_or_path, dst)
        else:
            dst.write_text(content_or_path)
    opts = " ".join(extra_opts)
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f"project(cluster_nvcc_{name} LANGUAGES CXX)\n"
        "find_package(cuda_emulator 0.2 REQUIRED)\n"
        f"add_executable(cluster_nvcc_{name} main.cpp)\n"
        f"target_link_libraries(cluster_nvcc_{name} PRIVATE cuda_emulator::cuda_emulator)\n"
        + (f"target_compile_options(cluster_nvcc_{name} PRIVATE {opts})\n" if opts else "")
    )
    subprocess.run(["cmake", "-S", str(src), "-B", str(bld), f"-DCMAKE_PREFIX_PATH={prefix}"], check=True, capture_output=True, text=True)
    return subprocess.run(["cmake", "--build", str(bld), "--parallel", "2"], capture_output=True, text=True), bld / f"cluster_nvcc_{name}"


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: check.py BUILD_DIR")
    build_dir = Path(sys.argv[1]).resolve()
    golden = json.loads(GOLDEN.read_text())

    with tempfile.TemporaryDirectory(prefix="cluster-nvcc-replay-") as tmp:
        work = Path(tmp)
        orig = work / "install-orig"
        prefix = work / "install-relocated"
        subprocess.run(["cmake", "--install", str(build_dir), "--prefix", str(orig)], check=True, capture_output=True, text=True)
        shutil.move(str(orig), str(prefix))
        subprocess.run([sys.executable, str(ROOT / "tools" / "check_core.py"), "--package", str(prefix)], check=True)

        # 1. Verify ordinary installed package remains opt-in (without -include nvcc.h or CUDA_EMU_ENABLE_CLUSTER).
        optin_src = '#include "cuda_builtins.h"\nint main() { return int(__clusterSizeInBlocks()); }\n'
        res, _ = build_consumer(prefix, work, "optin", [], {"main.cpp": optin_src})
        if res.returncode == 0:
            sys.exit("FAIL ordinary installed package exposed __clusterSizeInBlocks without opt-in")
        print("ok ordinary installed package remains opt-in (cluster names absent without -include nvcc.h)")

        # 2. Compile and replay retained cluster fixture with installed `-include nvcc.h` opt-in.
        res, exe = build_consumer(
            prefix, work, "replay", ["-include", "nvcc.h"],
            {"main.cpp": HERE / "replay.cpp", "kernels.h": CLUSTER / "kernels.h"},
        )
        if res.returncode != 0:
            sys.exit(f"FAIL installed nvcc.h build failed:\n{res.stdout}{res.stderr}")
        for blocks, seed, block_order, warp_order in ORDERS:
            out_bin = work / f"out-{blocks}-{seed}.bin"
            env = {**os.environ, "CUDA_EMU_BLOCK_ORDER": block_order, "CUDA_EMU_WARP_ORDER": warp_order}
            done = subprocess.run([str(exe), str(out_bin), str(blocks), str(seed)], env=env, capture_output=True, text=True, timeout=100)
            if done.returncode != 0 or done.stderr:
                sys.exit(f"FAIL replay {block_order}/{warp_order} returned {done.returncode}: {done.stderr}")
            got = parse_results(out_bin.read_bytes())
            diffs = [k for k in sorted(golden.keys() | got.keys()) if golden.get(k) != got.get(k)]
            if diffs:
                sys.exit(f"FAIL replay {block_order}/{warp_order} differed from gb10.json on {len(diffs)} launches: {diffs[:5]}")
        total_words = sum(n for n, _ in golden.values())
        print(f"ok installed nvcc.h replay: {len(golden)} launches, {total_words} words match gb10.json across {len(ORDERS)} schedules")

        # 3. Wrong-rank control: corrupt __clusterRelativeBlockRank() in a copy of the installed package.
        fault_prefix = work / "install-fault"
        shutil.copytree(prefix, fault_prefix)
        headers = list(fault_prefix.rglob("cluster.h"))
        if len(headers) != 1:
            sys.exit(f"FAIL expected 1 installed cluster.h, found {headers}")
        old = "return emu::cluster_place().rank; }"
        new = "return (emu::cluster_place().rank + 1u) % emu::cluster_place().size; }"
        text = headers[0].read_text()
        if text.count(old) != 1:
            sys.exit("FAIL could not locate __clusterRelativeBlockRank in installed cluster.h")
        headers[0].write_text(text.replace(old, new, 1))
        res_f, exe_f = build_consumer(
            fault_prefix, work, "fault", ["-include", "nvcc.h"],
            {"main.cpp": HERE / "replay.cpp", "kernels.h": CLUSTER / "kernels.h"},
        )
        if res_f.returncode != 0:
            sys.exit(f"FAIL wrong-rank control failed to build:\n{res_f.stdout}{res_f.stderr}")
        fault_bin = work / "fault.bin"
        done_f = subprocess.run([str(exe_f), str(fault_bin), "12", "1"], capture_output=True, text=True, timeout=100)
        if done_f.returncode == 0:
            got_f = parse_results(fault_bin.read_bytes())
            diffs_f = [k for k in sorted(golden.keys() | got_f.keys()) if golden.get(k) != got_f.get(k)]
            if not diffs_f:
                sys.exit("FAIL wrong-rank control was not detected against gb10.json")
            print(f"ok wrong-rank control caught ({len(diffs_f)} of {len(golden)} launches differed from gb10.json)")
        else:
            print(f"ok wrong-rank control caught (aborted with rc={done_f.returncode})")


if __name__ == "__main__":
    main()
