#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds replay.cpp against it and compares SECTION with gb10.txt.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
case "$section" in
  cache) pattern='^(cache |after cache )' ;;
  shared) pattern='^(sharedcfg |after sharedcfg )' ;;
  dynamic) pattern='^(attribute|set) 8 ' ;;
  carveout) pattern='^(attribute|set) 9 ' ;;
  cluster) pattern='^(attribute|set) 1[0-3] ' ;;
  policy) pattern='^(attribute|set) 1[45] ' ;;
  refused) pattern='^((attribute|set) 1[67] |set null|set not a kernel)' ;;
  errors) pattern='^(then (cache|sharedcfg|carveout)|launch )' ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/replay.cpp" -o "$work/replay.o"
for symbol in cudaFuncSetCacheConfig cudaFuncSetSharedMemConfig cudaFuncSetAttribute cudaFuncGetAttributes; do
  nm -u "$work/replay.o" | awk -v sym="$symbol" '$NF == sym { found=1 } END { exit !found }'
done
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
grep -E "$pattern" "$here/gb10.txt" > "$work/expected.txt"
test -s "$work/expected.txt"
"$work/replay" | grep -E "$pattern" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/replay" --wrong | grep -E "$pattern" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the control with each value one higher was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong-value control differs"
