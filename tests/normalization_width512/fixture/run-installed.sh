#!/usr/bin/env bash
set -euo pipefail
fixture=$(dirname "$(realpath "$0")")
python3 -B "$fixture/verify_reference.py"
python3 -B "$fixture/installed_check.py" "$fixture/norm_replay" nominal
python3 -B "$fixture/installed_check.py" "$fixture/norm_replay" partial-only
