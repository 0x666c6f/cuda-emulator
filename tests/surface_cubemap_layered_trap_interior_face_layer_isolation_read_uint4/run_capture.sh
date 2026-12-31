#!/usr/bin/env bash
set -eu
capture=$1
output=$2
"$capture" > "$output.tmp"
mv "$output.tmp" "$output"
