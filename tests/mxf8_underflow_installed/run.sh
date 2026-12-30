#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "${1:?pass a cuda-emulator source tree}")
out=$(realpath -m "${2:?pass a fresh results directory}")
mkdir "$out"
mutant="$out/floor-source"
cp -a "$source_dir" "$mutant"
python3 -IB - "$mutant/emu/tensor_sum.h" <<'PY'
from pathlib import Path
import sys

header = Path(sys.argv[1])
text = header.read_text()
assert text.count("-158 + kFraction") == 1
header.write_text(text.replace("-158 + kFraction", "-159 + kFraction"))
PY
for mode in Debug Release; do
  for arm in nominal wrong-floor; do
    tree="$source_dir"
    if [[ $arm == wrong-floor ]]; then tree="$mutant"; fi
    name="$mode-$arm"
    core="$out/core-$name"
    prefix="$out/prefix-$name"
    cmake -S "$tree" -B "$core" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
    cmake --build "$core" --parallel 4
    cmake --install "$core" --prefix "$prefix"
    python3 -IB "$tree/tools/check_core.py" --package "$prefix"
    bash "$kit/replay-installed.sh" "$prefix" "$mode" "$out/consumer-$name" "$arm"
  done
done
