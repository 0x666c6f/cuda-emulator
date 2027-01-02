import gzip
from pathlib import Path
import subprocess
import sys
import tempfile

fixture = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix="f64-add-layout-job1972-") as directory:
    scratch = Path(directory)
    for name in ("words.tsv", "direct-words.tsv"):
        (scratch / name).write_bytes(gzip.decompress((fixture / (name + ".gz")).read_bytes()))
    subprocess.run(
        ["bash", fixture / "run.sh", sys.argv[1], sys.argv[2], scratch / "replay", scratch],
        check=True,
    )
