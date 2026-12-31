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
# Refusal statuses and guard checks describe the CPU contract.
print(1, identity["rt_ver_rc"], identity["rt_ver"])
print(1, identity["rt_drv_ver_rc"], identity["drv_ver_rt"])
print(1, 1)
PY
"$work/consumer" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"

# Conflate the two version values while leaving statuses and guards alone.
awk 'NR == 1 { runtime = $3 } NR == 2 { $3 = runtime } { print }' \
  "$work/observed.txt" > "$work/wrong-version.txt"
if cmp -s "$work/expected.txt" "$work/wrong-version.txt"; then
  echo "Wrong-version control escaped detection" >&2
  exit 1
fi
echo "$config: both null calls refused, versions and guards matched, conflation caught"
