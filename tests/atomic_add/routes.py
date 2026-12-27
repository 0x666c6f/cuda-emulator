"""Optional whole-file CPU tests. Run with the path to the pinned Sparkplug checkout."""
import hashlib
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = "-std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -ffp-contract=off".split()
KERNELS = {
    "k05_router.cu": "ae81ca015cea98ce4dcc8daea60fa83da571d5a174f061c7f4e94d4e439d5925",
    "k06_batch.cu": "09f07c17880414399254adf26bc5b149c06f751e8e83945104fa9b7548ab1408",
}


def run(sparkplug, folder):
    cuda = sparkplug / "crates/sparkplug-cuda"
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"],
                   cwd=sparkplug, check=True)
    for name, digest in KERNELS.items():
        if hashlib.sha256((cuda / "kernels" / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"wrong input: {name}")

    def build(src, family, name):
        exe = folder / name
        includes = [src / "adapters/sparkplug", src / "emu", src / "emu/include",
                    cuda / "kernels", cuda / "shim", cuda / "include"]
        subprocess.run(["g++", *FLAGS, *(f"-I{x}" for x in includes), HERE / f"{family}.cpp",
                        src / "adapters/sparkplug/runtime.cpp", src / "emu/cuda_emu.cpp", "-o", exe], check=True)
        return exe

    k05 = build(ROOT, "k05", "router")
    subprocess.run([k05], check=True, timeout=30)
    gate = subprocess.run([k05, "gate"], capture_output=True, timeout=30)
    if gate.returncode != -signal.SIGABRT or b"cuda_emu: router gate requires logits_in (" not in gate.stderr:
        sys.exit("unsupported K05 gate did not abort as expected")
    print("K05: unsupported gate refused", flush=True)
    subprocess.run([build(ROOT, "k06", "batch")], check=True, timeout=30)

    # Break the shared operation in a private emulator copy, never the consumer.
    for directory in ("emu", "adapters/sparkplug"):
        shutil.copytree(ROOT / directory, folder / directory)
    header = folder / "emu/cuda_builtins.h"
    text = header.read_text()
    update = "__atomic_fetch_add(word, increment, __ATOMIC_RELAXED)"
    if text.count(update) != 1:
        sys.exit("cannot locate the atomic update")
    for family, fault, message in [
        ("k05", "*word", "K05: wrong active counts 4294967292 11"),
        ("k06", f"{update} + increment", "K06: queue word 32 expected 7 got 6"),
    ]:
        header.write_text(text.replace(update, fault))
        result = subprocess.run([build(folder, family, family)], timeout=30, capture_output=True, text=True)
        if result.returncode != 1 or result.stderr.strip() != message:
            sys.exit(f"{family}: expected {message}, got exit {result.returncode} {result.stderr}")
        print(f"{family}: caught {fault} ({message})", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]).resolve(), Path(tmp))
