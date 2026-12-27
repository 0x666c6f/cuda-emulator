"""What check.py and closure.py share: Sparkplug's files at one commit, and the compiler."""

from pathlib import Path
import subprocess
import sys
import tarfile

COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
CRATE = "crates/sparkplug-cuda"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ("-std=c++17 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()


def run(*command, **options):
    return subprocess.run([str(c) for c in command], capture_output=True, timeout=300, **options)


def compiler(*command):
    r = run("g++", *FLAGS, *command, text=True)
    if r.returncode:
        sys.exit(f"FAIL {' '.join(map(str, command))}\n{r.stderr}")
    return r.stderr


def sparkplug(repository, out):
    """The crate's sources, unpacked under `out`."""
    with subprocess.Popen(["git", "--no-replace-objects", "-C", repository, "archive", COMMIT,
                           *(f"{CRATE}/{d}" for d in ("kernels", "include", "shim"))], stdout=subprocess.PIPE) as git:
        with tarfile.open(fileobj=git.stdout, mode="r|") as tar:
            tar.extractall(out, filter="data")
    if git.returncode:
        sys.exit(f"FAIL git archive {COMMIT}")
    return out / CRATE


def includes(emulator, crate):
    paths = (emulator / "adapters/sparkplug", emulator / "emu", emulator / "emu/include", crate / "kernels", crate / "include", crate / "shim")
    return [f"-I{p}" for p in paths]
