#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build=${1:?pass the package build directory}
mode=${2:?pass Debug or Release}
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# The consumer stays in the build folder, so that CTest runs its three checks by name as well.
consumer="$build/w25_installed/consumer-$mode"
rm -rf -- "$consumer"
mkdir -p -- "$(dirname "$consumer")"

cmake --install "$build" --config "$mode" --prefix "$work/package"
python3 -IB "$here/../../tools/check_core.py" --package "$work/package"
bash "$here/replay-installed.sh" "$work/package" "$mode" "$consumer"
