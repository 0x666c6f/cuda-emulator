#!/usr/bin/env bash
# Optional GPU reproducer (GB10 / sm_121a). Usage: ./run_gpu.sh [CUDA_ROOT]   (default /usr/local/cuda)
set -euo pipefail
cd "$(dirname "$0")"
CUDA=${1:-/usr/local/cuda}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
"$CUDA/bin/ptxas" -arch=sm_121a min.ptx -o "$work/min.cubin"
"$CUDA/bin/cuobjdump" -sass "$work/min.cubin" | grep -E 'Function|HADD2|HFMA2|FFMA|F2FP'
"$CUDA/bin/nvcc" -std=c++17 -O2 runner.cu -lcuda -o "$work/runner"
python3 -I gen_inputs.py "$work/in1.bin"
"$work/runner" "$work/min.cubin" 5 "$work/in1.bin" "$work/out.bin" 3
sha256sum "$work/in1.bin" "$work/out.bin" | sed "s|$work/||"
python3 -I check.py "$work/in1.bin" "$work/out.bin"
