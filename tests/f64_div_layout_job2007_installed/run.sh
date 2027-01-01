#!/usr/bin/env bash
set -euo pipefail
fixture=$(cd "$(dirname "$0")" && pwd)
build=$(cd "${1:?pass an emulator package build directory}" && pwd)
mode=${2:?pass Debug or Release}
mkdir "${3:?pass a fresh replay output directory}"
out=$(cd "$3" && pwd)
cmake --install "$build" --config "$mode" --prefix "$out/staged" > "$out/install.log"
prefix="$out/relocated package"
mv "$out/staged" "$prefix"
include="$prefix/include/cuda-emulator"
words_dir=${4:?pass the decompressed capture directory}
translator="$fixture/../../tools/inline_ptx.py"
cxx=${CXX:-g++}
flags=(-std=c++17 -DCUDA_EMU_CORE_TYPES_ONLY -ffp-contract=off -pthread)
case "$mode" in
  Debug) flags+=(-O0) ;;
  Release) flags+=(-O3) ;;
  *) exit 2 ;;
esac
"$cxx" "${flags[@]}" -DCUDA_EMULATOR_TRANSLATE_PTX -I"$include" -I"$include/include" \
  -E -P "$fixture/replay.cpp" -o "$out/replay.raw.ii"
python3 -B "$translator" "$out/replay.raw.ii" --strict \
  --report "$out/lowering.json" -o "$out/replay.ii"
"$cxx" "${flags[@]}" "$out/replay.ii" "$prefix/lib/libcuda_emulator_sim.a" -o "$out/replay"
python3 -B "$fixture/check.py" "$words_dir/words.tsv" "$fixture/layouts.json" "$out" > "$out/evidence.json"
cat "$out/evidence.json"
