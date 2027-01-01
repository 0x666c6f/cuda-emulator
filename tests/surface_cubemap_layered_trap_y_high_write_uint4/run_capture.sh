#!/usr/bin/env bash
set -eu
capture=$1
output=$2
: > "$output.tmp"
for name in high_y_one high_y_two wrong_axis legal transposed; do
  status=0
  "$capture" "$name" >> "$output.tmp" || status=$?
  case "$name" in
    high_y_one|high_y_two|wrong_axis) expected=70 ;;
    *) expected=0 ;;
  esac
  test "$status" -eq "$expected"
done
mv "$output.tmp" "$output"
