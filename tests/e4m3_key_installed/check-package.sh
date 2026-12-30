#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

build=${1:?pass the package build directory}
mode=${2:?pass Debug or Release}
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

cmake --install "$build" --config "$mode" --prefix "$work/staged"
mv -- "$work/staged" "$work/relocated package"
python3 -IB "$here/../../tools/check_core.py" --package "$work/relocated package"
bash "$here/run.sh" "$work/relocated package" "$mode" "$work/consumer"
