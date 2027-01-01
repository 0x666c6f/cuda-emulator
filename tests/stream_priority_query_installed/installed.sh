#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1")
config=$2
if [[ -n ${3:-} ]]; then
  work=$(realpath -m "$3")
  mkdir "$work"
else
  work=$(mktemp -d)
  trap 'cmake -E rm -rf "$work"' EXIT
fi
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
test ! -e "$work/original"
python3 -IB "$here/../../tools/check_core.py" --package "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
c++ -std=c++17 -I"$prefix/include/cuda-emulator/include" "$here/replay.cpp" "$archive" -pthread -o "$work/consumer"

python3 -IB - "$here/../runtime_api/gb10_golden.json" > "$work/expected.txt" <<'PY'
import json
from pathlib import Path
import sys

capture = json.loads(Path(sys.argv[1]).read_text())
stream, = [value for value in capture.values() if isinstance(value, dict) and "s1_prio" in value]
assert stream["s1_prio"] == capture["identity"]["greatest_prio"]
# The capture supplies the output. The successful status and guards are CPU checks.
print(0, stream["s1_prio"], 1, 1)
PY
"$work/consumer" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"

# Model a query that incorrectly returns the original unclamped request.
awk '{$2 = -999; print}' "$work/observed.txt" > "$work/wrong-output.txt"
if cmp -s "$work/expected.txt" "$work/wrong-output.txt"; then
  echo "Unclamped-output control escaped detection" >&2
  exit 1
fi
echo "$config: clamped priority and both guards matched, unclamped output caught"
