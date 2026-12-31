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

identity = json.loads(Path(sys.argv[1]).read_text())["identity"]
# The in-tree Runtime test supplies the null-output expectation.
print(1, identity["rt_cnt_rc"], identity["dev_cnt_rt"])
PY
"$work/consumer" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
awk '{$1 = 0; print}' "$work/observed.txt" > "$work/wrong-status.txt"
if cmp -s "$work/expected.txt" "$work/wrong-status.txt"; then
  echo "Wrong-status control escaped detection" >&2
  exit 1
fi
echo "$config: null output refused, valid count matched, wrong status caught"
