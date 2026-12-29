# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

sdk = Path(sys.argv[1]).read_text().splitlines()
normal = Path(sys.argv[2]).read_text().splitlines()
wrong = Path(sys.argv[3]).read_text().splitlines()
if sdk != normal:
    raise SystemExit("Installed layout differs from the SDK")
if len(wrong) != len(sdk):
    raise SystemExit("Wrong-layout control emitted the wrong record count")
delta = [after.split()[0] for before, after in zip(sdk, wrong) if before != after]
if delta != ["LayoutValue", "LayoutAttribute"]:
    raise SystemExit(f"Wrong-layout control must alter only the two size/alignment pairs: {delta}")
print("Matched SDK types and layout. Rejected size-preserving wrong-alignment control.")
