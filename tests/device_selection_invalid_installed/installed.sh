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
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include/include" "$here/replay.cpp" "$archive" -pthread -o "$work/consumer"

python3 -IB - "$here/../runtime_api/gb10_golden.json" > "$work/expected.txt" <<'PY'
import json
from pathlib import Path
import sys

capture = json.loads(Path(sys.argv[1]).read_text())
section, = [value for value in capture.values() if isinstance(value, dict) and "rt_set_bad" in value]
assert section["dev_cnt_rt"] == 1
print(*(section[key] for key in ("rt_set_0", "rt_set_bad", "rt_get_dev", "cur_dev")))
PY
"$work/consumer" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/consumer" --wrong-state > "$work/fault.txt"
if cmp -s "$work/expected.txt" "$work/fault.txt"; then
  echo "Wrong-state control escaped detection" >&2
  exit 1
fi
awk '{ $4 = 1; print }' "$work/expected.txt" > "$work/expected-fault.txt"
diff -u "$work/expected-fault.txt" "$work/fault.txt"
echo "$config: invalid ordinal refused, selected device preserved, wrong-state control caught"
