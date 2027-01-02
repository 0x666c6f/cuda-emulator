#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
out=$(realpath -m "$2")
modes=${3:-Debug Release}
for mode in $modes; do
  prefix="$out/prefix-$mode"
  python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
  fault="$out/swapped-$mode"
  test ! -e "$fault"
  cp -a "$prefix" "$fault"
  python3 -IB - "$fault/include/cuda-emulator/cuda_builtins.h" <<'PY'
from pathlib import Path
import sys

header = Path(sys.argv[1])
s = header.read_text()
old = "(uint64_t(uint32_t(hi)) << 32) | uint32_t(lo)"
assert s.count(old) == 1
header.write_text(s.replace(old, "(uint64_t(uint32_t(lo)) << 32) | uint32_t(hi)"))
PY
  for arm in nominal swap; do
    active="$prefix"
    if [[ $arm == swap ]]; then active="$fault"; fi
    consumer="$out/consumer-$mode-$arm"
    test ! -e "$consumer"
    env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
      cmake -G "Unix Makefiles" -S "$kit/fixture" -B "$consumer" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$active" \
      -DREPLAY_ARM="$arm" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
    cmake --build "$consumer"
    d="$consumer/CMakeFiles/float_bits_replay.dir"
    grep -Fq -- "$active/include/cuda-emulator/cuda_builtins.h" "$d/replay.cpp.o.d"
    grep -Fq -- "$active/lib/" "$d/link.txt"
    printf '%s %s\n' "$mode" "$arm"
    ctest --test-dir "$consumer" --no-tests=error --output-on-failure -V
  done
  negative="$out/consumer-$mode-swap/float_bits_replay"
  negative_log="$out/wrong-half-$mode.log"
  if python3 -IB "$kit/fixture/check.py" "$negative" nominal > "$negative_log" 2>&1; then
    echo "Swapped half unexpectedly passed the nominal comparison" >&2
    exit 1
  fi
  grep -Fx -- 'AssertionError: [0, 0, 0, 0, 0, 131071]' "$negative_log"
done
