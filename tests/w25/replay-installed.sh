#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

kit=$(dirname "$(realpath "$0")")
prefix=$(realpath "${1:?pass an installed package}")
mode=${2:?pass Debug or Release}
out=$(realpath -m "${3:?pass a fresh consumer directory}")
case "$mode" in Debug|Release) ;; *) exit 2 ;; esac
test ! -e "$out"
env -u CPATH -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH -u CMAKE_PREFIX_PATH -u cuda_emulator_DIR \
  cmake -G 'Unix Makefiles' -S "$kit" -B "$out" -DCMAKE_BUILD_TYPE="$mode" \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
    -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF -DBUILD_TESTING=ON
cmake --build "$out" --parallel 2
for target in w25_groups w25_replay; do
  folder="$out/CMakeFiles/$target.dir"
  grep -Fq -- "$prefix/include/cuda-emulator/w25.h" "$folder/"*.o.d
  grep -Fq -- "$prefix/lib/libcuda_emulator_sim.a" "$folder/link.txt"
done
ulimit -c 0
ctest --test-dir "$out" --output-on-failure --no-tests=error -V

# Run the wrong default through the nominal verifier as well.
driver="$out/w25_separate_default"
cat > "$driver" <<'DRIVER'
#!/usr/bin/env bash
exec "$(dirname "$0")/w25_replay" --separate-default "$@"
DRIVER
chmod u+x "$driver"
fault_log="$out/nominal-rejection.log"
if python3 -IB "$kit/replay.py" "$driver" > "$fault_log" 2>&1; then
  echo 'Nominal verifier unexpectedly accepted split rounding' >&2
  exit 1
fi
grep -Fx -- 'ValueError: GB10 fused/default mismatch for seed 48289' "$fault_log"
