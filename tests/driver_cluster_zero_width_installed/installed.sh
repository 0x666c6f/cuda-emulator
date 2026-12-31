#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
build=$1
cfg=$2
libdir=$3
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$cfg" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
bash "$here/replay.sh" "$prefix" "$libdir" "$work"
