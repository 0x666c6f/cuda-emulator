#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -n ${3:-} ]]; then
  work=$3
  mkdir "$work"
else
  work=$(mktemp -d)
  trap 'cmake -E rm -rf "$work"' EXIT
fi
prefix="$work/relocated package"
cmake --install "$1" --config "$2" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
test ! -e "$work/original"
python3 -IB "$here/../../tools/check_core.py" --package "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
c++ -std=c++17 -I"$prefix/include/cuda-emulator/include" "$here/replay.cpp" "$archive" -pthread -o "$work/replay"
awk '
  $1=="case" && ($2=="portable" || $2=="allowed") &&
  ($4 ~ /^mode=[012]$/ || ($4=="mode=-1" && $5=="threads=32" &&
    (($3=="width=-1" && $6=="grid=2" && $7=="smem=0") ||
     ($3=="width=2" && $6=="grid=4" && $7=="smem=49153")))) {
    split($8,p,/[,=]/); split($9,a,/[,=]/);
    print ($2=="allowed")+0, substr($3,7), substr($4,6), substr($5,9), substr($6,6), substr($7,6),
          p[2], p[4], a[2], a[4]
  }' "$here/../cluster_occupancy/gb10.txt" > "$work/expected.txt"
awk '$3>=0 { if ($7!=1 || $8!=-99 || $9!=1 || $10!=-99) exit 1; refusals++ }
     $3<0 { if ($7!=0 || $9!=0) exit 1; controls++ }
     END { if (refusals!=36 || controls!=4) exit 1 }' "$work/expected.txt"
cut -d' ' -f1-6 "$work/expected.txt" > "$work/inputs.txt"
for sentinel in -99 1234567; do
  "$work/replay" "$sentinel" < "$work/inputs.txt" > "$work/observed-$sentinel.txt"
  awk -v sentinel="$sentinel" '$3>=0 {$8=sentinel; $10=sentinel} {print}' \
      "$work/expected.txt" > "$work/expected-$sentinel.txt"
  diff -u "$work/expected-$sentinel.txt" "$work/observed-$sentinel.txt"
done
awk '$3>=0 {$8=0} {print}' "$work/observed--99.txt" > "$work/clobbered.txt"
if cmp -s "$work/expected--99.txt" "$work/clobbered.txt"; then
  echo 'Refusal-write control escaped detection' >&2
  exit 1
fi
echo 'Both Driver queries: 36 refusal rows and four legal controls matched with both sentinels; clobber rejected'
