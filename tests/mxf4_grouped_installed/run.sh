#!/usr/bin/env bash
set -euo pipefail
kit=$(dirname "$(realpath "$0")")
source_dir=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
fault="$out/fault-source"
test ! -e "$fault"
cp -a "$source_dir" "$fault"
python3 -IB - "$fault/emu/cuda_emu.cpp" <<'PY'
from pathlib import Path
import sys

file = Path(sys.argv[1])
text = file.read_text()
a = text.index("static int64_t mxf4_align")
b = text.index("[[gnu::noinline", a)
part = text[a:b]
assert part.count("if (active)") == 1
file.write_text(text[:a] + part.replace("if (active)", "if (true)") + text[b:])
PY
for mode in Debug Release; do
  for arm in nominal fault; do
    tree="$source_dir"
    if [[ $arm == fault ]]; then tree="$fault"; fi
    build="$out/build-$mode-$arm"
    prefix="$out/prefix-$mode-$arm"
    consumer="$out/consumer-$mode-$arm"
    test ! -e "$build" && test ! -e "$prefix" && test ! -e "$consumer"
    cmake -S "$tree" -B "$build" -DCMAKE_BUILD_TYPE="$mode" -DBUILD_TESTING=OFF
    cmake --build "$build" --parallel 6
    cmake --install "$build" --prefix "$prefix"
    python3 -IB "$source_dir/tools/check_core.py" --package "$prefix"
    env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
      cmake -G "Unix Makefiles" -S "$kit/fixture" -B "$consumer" -DCMAKE_BUILD_TYPE="$mode" -DCMAKE_PREFIX_PATH="$prefix" \
      -DREPLAY_ARM="$arm" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
    cmake --build "$consumer"
    d="$consumer/CMakeFiles/mxf4_replay.dir"
    rg -Fq "$prefix/include/cuda-emulator/mxf4_emu.h" "$d/warp.cpp.o.d"
    rg -Fq "$prefix/lib/" "$d/link.txt"
    printf '%s %s\n' "$mode" "$arm"
    ctest --test-dir "$consumer" --no-tests=error --output-on-failure -V
  done
  rejected="$out/$mode.rejected"
  if python3 -IB "$kit/fixture/check.py" "$out/consumer-$mode-fault/mxf4_replay" nominal > "$rejected" 2>&1; then
    echo "$mode nominal verifier accepted the all-zero-half fault" >&2
    exit 1
  fi
  grep -Fx 'second: expected 0 differences, got 4467' "$rejected"
  grep -Fx 'third: expected 0 differences, got 38496' "$rejected"
done
