#!/usr/bin/env bash
set -eu
capture=$1
output=$2
: > "$output.tmp"
for name in cube_zero cube_one; do
  "$capture" "$name" >> "$output.tmp"
done
mv "$output.tmp" "$output"
