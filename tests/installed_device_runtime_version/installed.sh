#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
build=$(realpath "$1")
config=$2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated-prefix"
cmake --install "$build" --config "$config" --prefix "$work/staging-prefix" > "$work/install.log"
mv "$work/staging-prefix" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix"

cp -R "$here/consumer" "$work/source"
cmake -S "$work/source" -B "$work/consumer" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$work/consumer" --parallel 2
for target in readback-legacy readback-per-thread; do
  grep -m1 -F "$prefix/include/cuda-emulator/include/cuda_runtime_api.h" \
    "$work/consumer/CMakeFiles/$target.dir/"*.o.d > /dev/null
  grep -F "$prefix/" "$work/consumer/CMakeFiles/$target.dir/link.txt" |
    grep -F 'libcuda_emulator_sim.a' > /dev/null
done

python3 -IB "$here/check.py" "$work/consumer/readback-legacy" "$work/consumer/readback-per-thread"
