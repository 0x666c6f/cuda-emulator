#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'usage: run.sh EMULATOR_BUILD Debug|Release' >&2
  exit 2
fi
fixture=$(cd "$(dirname "$0")" && pwd)
build=$(cd "$1" && pwd)
config=$2
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
package="$out/relocated package"
cmake --install "$build" --config "$config" --prefix "$out/staged-package"
mv "$out/staged-package" "$package"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -S "$fixture" -B "$out/consumer" -G 'Unix Makefiles' -DCMAKE_BUILD_TYPE="$config" \
  -DCMAKE_PREFIX_PATH="$package" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
  -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF
cmake --build "$out/consumer" --parallel 2
package_deps=${package// /\\ }
depfile="$out/consumer/CMakeFiles/ddiv_replay.dir/replay.cpp.o.d"
for header in cuda_builtins.h rounding.h; do
  grep -Fq -- "$package_deps/include/cuda-emulator/$header" "$depfile"
done
cmake --install "$out/consumer" --prefix "$out/staged-consumer"
mv "$out/staged-consumer" "$out/relocated consumer"
cd "$out/relocated consumer"
bin/ddiv_replay "$fixture/inputs.bin" "$fixture/expected.bin"
if bin/ddiv_replay "$fixture/inputs.bin" "$fixture/expected.bin" --round-toward-zero > "$out/control.log"; then
  echo 'wrong-rounding control escaped detection' >&2
  exit 1
else
  [[ $? == 1 ]]
fi
cat "$out/control.log"
diff -u - "$out/control.log" <<'EXPECTED'
__ddiv_rd 0/2048 mismatches
__ddiv_rn 894/2048 mismatches
__ddiv_ru 0/2048 mismatches
__ddiv_rz 0/2048 mismatches
EXPECTED
