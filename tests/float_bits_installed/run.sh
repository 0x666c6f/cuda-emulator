#!/usr/bin/env bash
# Usage: run.sh <emulator build directory> <Debug|Release> <fresh output directory>
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$kit/../..")
build=$(realpath "$1")
mode=$2
out=$(realpath -m "$3")
test ! -e "$out"
mkdir -p "$out"
cmake --install "$build" --config "$mode" --prefix "$out/staged-$mode"
mv "$out/staged-$mode" "$out/prefix-$mode"
bash "$kit/check-installs.sh" "$source_dir" "$out" "$mode"
